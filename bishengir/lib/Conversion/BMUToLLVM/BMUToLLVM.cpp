//===- BMUToLLVM.cpp - Convert BMU semantic ops to intrinsic wrappers -----===//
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
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/BMUToLLVM/BMUToLLVM.h"
#include "bishengir/Dialect/BMU/IR/BMU.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>
#include <string>

// Generate the pass base class from ODS.
namespace mlir {
#define GEN_PASS_DEF_CONVERTBMUTOLLVM
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::bmu;

//===----------------------------------------------------------------------===//
// Helpers.
//===----------------------------------------------------------------------===//

namespace {

/// Get the pipe encoding as an i64 attribute. The encoding comes from the
/// dialect, so the pass keeps no second copy of the pipe numbering.
static IntegerAttr getPipeAttr(PatternRewriter &rewriter, Pipe pipe) {
  return rewriter.getI64IntegerAttr(bmu::getPipeEncoding(pipe));
}

// The wrappers are created through their typed ODS builders, never through a
// hand-built `OperationState`: `size`, `seg` and `pipe` are op *properties* of
// the generated wrapper, and only the builder initializes them. Filling the
// same names with `OperationState::addAttribute` writes the discardable
// attribute dictionary instead and leaves the properties unset, which the
// generated verifier rejects.
//
// Dispatching on the buffer also keeps the intrinsic names in one place: the
// name is the op's own, so a buffer added to or renamed in the dialect cannot
// leave a stale string here that only fails at op creation time.

/// Emit the alloc_reg wrapper of `buffer`, i.e. `(size, seg, pipe) -> ptr`.
static Value createAllocRegIntr(OpBuilder &builder, Location loc, Buffer buffer,
                                Type resultTy, Value size, IntegerAttr seg,
                                IntegerAttr pipe) {
  switch (buffer) {
  case Buffer::UB:
    return builder.create<UBufAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L1:
    return builder.create<CBufAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0A:
    return builder.create<CAAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0B:
    return builder.create<CBAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0C:
    return builder.create<CCAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::FB:
    return builder.create<FBufAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::BT:
    return builder.create<BTAllocRegIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Emit the alloc_imm wrapper of `buffer`, i.e. `(size, seg, pipe) -> ptr`.
/// The region allocation reuses it, so the wrapper is emitted for every buffer.
static Value createAllocImmIntr(OpBuilder &builder, Location loc, Buffer buffer,
                                Type resultTy, IntegerAttr size,
                                IntegerAttr seg, IntegerAttr pipe) {
  switch (buffer) {
  case Buffer::UB:
    return builder.create<UBufAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L1:
    return builder.create<CBufAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0A:
    return builder.create<CAAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0B:
    return builder.create<CBAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::L0C:
    return builder.create<CCAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::FB:
    return builder.create<FBufAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  case Buffer::BT:
    return builder.create<BTAllocImmIntrOp>(loc, resultTy, size, seg, pipe)
        ->getResult(0);
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Emit the free_reg wrapper of `buffer`, i.e. `(addr, size, pipe) -> void`.
static void createFreeRegIntr(OpBuilder &builder, Location loc, Buffer buffer,
                              Value addr, Value size, IntegerAttr pipe) {
  switch (buffer) {
  case Buffer::UB:
    builder.create<UBufFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L1:
    builder.create<CBufFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0A:
    builder.create<CAFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0B:
    builder.create<CBFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0C:
    builder.create<CCFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::FB:
    builder.create<FBufFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::BT:
    builder.create<BTFreeRegIntrOp>(loc, addr, size, pipe);
    return;
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Emit the free_imm wrapper of `buffer`, i.e. `(addr, size, pipe) -> void`.
/// The region release reuses it.
static void createFreeImmIntr(OpBuilder &builder, Location loc, Buffer buffer,
                              Value addr, IntegerAttr size, IntegerAttr pipe) {
  switch (buffer) {
  case Buffer::UB:
    builder.create<UBufFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L1:
    builder.create<CBufFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0A:
    builder.create<CAFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0B:
    builder.create<CBFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::L0C:
    builder.create<CCFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::FB:
    builder.create<FBufFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  case Buffer::BT:
    builder.create<BTFreeImmIntrOp>(loc, addr, size, pipe);
    return;
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Emit the set_segm wrapper of `buffer`, i.e. `(value) -> void`.
static void createSetSegmIntr(OpBuilder &builder, Location loc, Buffer buffer,
                              Value value) {
  switch (buffer) {
  case Buffer::UB:
    builder.create<SetSegmUbIntrOp>(loc, value);
    return;
  case Buffer::L1:
    builder.create<SetSegmL1IntrOp>(loc, value);
    return;
  case Buffer::L0A:
    builder.create<SetSegmL0aIntrOp>(loc, value);
    return;
  case Buffer::L0B:
    builder.create<SetSegmL0bIntrOp>(loc, value);
    return;
  case Buffer::L0C:
    builder.create<SetSegmL0cIntrOp>(loc, value);
    return;
  case Buffer::FB:
    builder.create<SetSegmFbIntrOp>(loc, value);
    return;
  case Buffer::BT:
    builder.create<SetSegmBtIntrOp>(loc, value);
    return;
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Emit the get_segm wrapper of `buffer`, i.e. `() -> i64`.
static Value createGetSegmIntr(OpBuilder &builder, Location loc, Buffer buffer,
                               Type resultTy) {
  switch (buffer) {
  case Buffer::UB:
    return builder.create<GetSegmUbIntrOp>(loc, resultTy)->getResult(0);
  case Buffer::L1:
    return builder.create<GetSegmL1IntrOp>(loc, resultTy)->getResult(0);
  case Buffer::L0A:
    return builder.create<GetSegmL0aIntrOp>(loc, resultTy)->getResult(0);
  case Buffer::L0B:
    return builder.create<GetSegmL0bIntrOp>(loc, resultTy)->getResult(0);
  case Buffer::L0C:
    return builder.create<GetSegmL0cIntrOp>(loc, resultTy)->getResult(0);
  case Buffer::FB:
    return builder.create<GetSegmFbIntrOp>(loc, resultTy)->getResult(0);
  case Buffer::BT:
    return builder.create<GetSegmBtIntrOp>(loc, resultTy)->getResult(0);
  }
  llvm_unreachable("unknown BMU buffer");
}

/// Type of the value produced (alloc) or consumed (free) by the buffer's
/// intrinsic wrapper: a pointer in the buffer's address space, or an i64 scalar
/// for BT — BT has no address space, and llvm.hivm.BUF.ALLOC.REG.BT and
/// llvm.hivm.BUF.FREE.REG.BT are declared over i64.
static Type getHandleIntrinsicType(MLIRContext *ctx, Buffer buffer,
                                   const BMUBufferInfo *info) {
  if (isScalarHandleBuffer(buffer))
    return IntegerType::get(ctx, 64);
  return LLVM::LLVMPointerType::get(ctx, info->addressSpace);
}

/// Extract the pointer held by a memref descriptor handle.
static Value extractHandlePointer(Location loc, Value descriptor,
                                  ConversionPatternRewriter &rewriter) {
  return MemRefDescriptor(descriptor).allocatedPtr(rewriter, loc);
}

} // namespace

//===----------------------------------------------------------------------===//
// Lowering patterns.
//===----------------------------------------------------------------------===//

namespace {

/// ALLOC_REG lowering: bmu.alloc_reg -> bmu.intr.hivm.BUF.ALLOC.REG.{BUF}
/// Parameter order: (size, seg, pipe) — matches the A6 contract.
///
/// The wrapper produces the raw allocation; the semantic result is a memref (or
/// an i64 scalar for BT), so the wrapper result type comes from the buffer
/// rather than from the op result. Non-BT allocations are completed with a
/// memref descriptor, which is what downstream LLVM-level consumers expect.
struct BMUAllocRegLowering : public ConvertOpToLLVMPattern<BMUAllocRegOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUAllocRegOp op, BMUAllocRegOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    Type resultTy =
        getHandleIntrinsicType(rewriter.getContext(), op.getBuffer(), info);

    Value raw = createAllocRegIntr(rewriter, loc, op.getBuffer(), resultTy,
                                   adaptor.getSize(), op.getSegAttr(),
                                   getPipeAttr(rewriter, op.getPipe()));

    if (isScalarHandleBuffer(op.getBuffer())) {
      rewriter.replaceOp(op, raw);
      return success();
    }

    auto memRefTy = cast<MemRefType>(op.getAddr().getType());
    // Complete the raw allocation with a memref descriptor, so that the handle
    // is an LLVM-level memref: allocatedPtr and alignedPtr are the allocated
    // pointer, and the static shape provides offset/sizes/strides.
    SmallVector<Value> sizes, strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefTy, /*dynamicSizes=*/{}, rewriter,
                             sizes, strides, sizeBytes);
    Value descriptor = createMemRefDescriptor(loc, memRefTy, raw, raw, sizes,
                                              strides, rewriter);
    rewriter.replaceOp(op, {descriptor});
    return success();
  }
};

/// ALLOC_IMM lowering: bmu.alloc_imm -> bmu.intr.hivm.BUF.ALLOC.IMM.{BUF}
/// Parameter order: (size, seg, pipe) — all immediates.
struct BMUAllocImmLowering : public ConvertOpToLLVMPattern<BMUAllocImmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUAllocImmOp op, BMUAllocImmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    Type resultTy =
        getHandleIntrinsicType(rewriter.getContext(), op.getBuffer(), info);

    Value raw = createAllocImmIntr(rewriter, loc, op.getBuffer(), resultTy,
                                   op.getSizeAttr(), op.getSegAttr(),
                                   getPipeAttr(rewriter, op.getPipe()));

    if (isScalarHandleBuffer(op.getBuffer())) {
      rewriter.replaceOp(op, raw);
      return success();
    }

    auto memRefTy = cast<MemRefType>(op.getAddr().getType());
    // Complete the raw allocation with a memref descriptor, so that the handle
    // is an LLVM-level memref: allocatedPtr and alignedPtr are the allocated
    // pointer, and the static shape provides offset/sizes/strides.
    SmallVector<Value> sizes, strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefTy, /*dynamicSizes=*/{}, rewriter,
                             sizes, strides, sizeBytes);
    Value descriptor = createMemRefDescriptor(loc, memRefTy, raw, raw, sizes,
                                              strides, rewriter);
    rewriter.replaceOp(op, {descriptor});
    return success();
  }
};

/// FREE_REG lowering: bmu.free_reg -> bmu.intr.hivm.BUF.FREE.REG.{BUF}
/// Parameter order: (addr, size, pipe) — no seg (the A6 BUF_FREE contract
/// has no seg).
struct BMUFreeRegLowering : public ConvertOpToLLVMPattern<BMUFreeRegOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUFreeRegOp op, BMUFreeRegOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    // A non-BT handle is a memref descriptor: free the pointer it owns. BT
    // handles are already i64 scalar addresses.
    Value addr = adaptor.getAddr();
    if (!isScalarHandleBuffer(op.getBuffer()))
      addr = extractHandlePointer(loc, addr, rewriter);

    createFreeRegIntr(rewriter, loc, op.getBuffer(), addr, adaptor.getSize(),
                      getPipeAttr(rewriter, op.getPipe()));
    rewriter.eraseOp(op);
    return success();
  }
};

/// FREE_IMM lowering: bmu.free_imm -> bmu.intr.hivm.BUF.FREE.IMM.{BUF}
/// Parameter order: (addr, size, pipe) — no seg.
struct BMUFreeImmLowering : public ConvertOpToLLVMPattern<BMUFreeImmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUFreeImmOp op, BMUFreeImmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    // A non-BT handle is a memref descriptor: free the pointer it owns. BT
    // handles are already i64 scalar addresses.
    Value addr = adaptor.getAddr();
    if (!isScalarHandleBuffer(op.getBuffer()))
      addr = extractHandlePointer(loc, addr, rewriter);

    createFreeImmIntr(rewriter, loc, op.getBuffer(), addr, op.getSizeAttr(),
                      getPipeAttr(rewriter, op.getPipe()));
    rewriter.eraseOp(op);
    return success();
  }
};

/// design: bmu#s.3.3.6
///
/// ALLOC_REGION_IMM lowering: bmu.alloc_region_imm ->
/// bmu.intr.hivm.BUF.ALLOC.IMM.{BUF}
/// followed by llvm.ptrtoint.
///
/// The region base is an i64 byte address (design 3.3.6), so the slice
/// allocation intrinsic, which yields a pointer in the buffer's address space,
/// is completed with a pointer-to-integer cast. No region-specific hardware
/// intrinsic is needed.
struct BMUAllocRegionImmLowering
    : public ConvertOpToLLVMPattern<BMUAllocRegionImmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUAllocRegionImmOp op, BMUAllocRegionImmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    Type pointerTy =
        getHandleIntrinsicType(rewriter.getContext(), op.getBuffer(), info);
    // The region base is an i64 byte address, so a scalar-handle buffer (BT)
    // would need a pointer-to-int cast of an i64. The dialect rejects region
    // allocations on a buffer without ring geometry; refuse here as well rather
    // than build an invalid `llvm.ptrtoint`.
    if (isScalarHandleBuffer(op.getBuffer()))
      return rewriter.notifyMatchFailure(
          op, "a region allocation on a scalar-handle buffer has no address "
              "space to cast from");
    Value raw = createAllocImmIntr(rewriter, loc, op.getBuffer(), pointerTy,
                                   op.getSizeAttr(), op.getSegAttr(),
                                   getPipeAttr(rewriter, op.getPipe()));

    auto base =
        rewriter.create<LLVM::PtrToIntOp>(loc, rewriter.getI64Type(), raw);
    rewriter.replaceOp(op, base.getResult());
    return success();
  }
};

/// FREE_REGION_IMM lowering: bmu.free_region_imm -> llvm.inttoptr + the
/// BUF.FREE.IMM.{BUF} intrinsic. The reverse of ALLOC_REGION_IMM.
struct BMUFreeRegionImmLowering
    : public ConvertOpToLLVMPattern<BMUFreeRegionImmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUFreeRegionImmOp op, BMUFreeRegionImmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Location loc = op.getLoc();
    Type pointerTy =
        getHandleIntrinsicType(rewriter.getContext(), op.getBuffer(), info);
    if (isScalarHandleBuffer(op.getBuffer()))
      return rewriter.notifyMatchFailure(
          op, "a region release on a scalar-handle buffer has no address space "
              "to cast to");
    auto pointer =
        rewriter.create<LLVM::IntToPtrOp>(loc, pointerTy, adaptor.getBase());
    createFreeImmIntr(rewriter, loc, op.getBuffer(), pointer.getResult(),
                      op.getSizeAttr(), getPipeAttr(rewriter, op.getPipe()));
    rewriter.eraseOp(op);
    return success();
  }
};

/// SET_SEGM lowering: bmu.set_segm -> bmu.intr.hivm.SET.BMU.SEGM.{BUF}
struct BMUSetSegmLowering : public ConvertOpToLLVMPattern<BMUSetSegmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUSetSegmOp op, BMUSetSegmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    createSetSegmIntr(rewriter, op.getLoc(), op.getBuffer(),
                      adaptor.getValue());
    rewriter.eraseOp(op);
    return success();
  }
};

/// GET_SEGM lowering: bmu.get_segm -> bmu.intr.hivm.GET.BMU.SEGM.{BUF}
struct BMUGetSegmLowering : public ConvertOpToLLVMPattern<BMUGetSegmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(BMUGetSegmOp op, BMUGetSegmOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *info = getBMUBufferInfo(op.getBuffer());
    if (!info)
      return rewriter.notifyMatchFailure(op, "unsupported buffer type");

    Value value = createGetSegmIntr(rewriter, op.getLoc(), op.getBuffer(),
                                    op.getValue().getType());
    rewriter.replaceOp(op, value);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Public API.
//===----------------------------------------------------------------------===//

void mlir::populateBMUToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                               RewritePatternSet &patterns) {
  patterns
      .add<BMUAllocRegLowering, BMUAllocImmLowering, BMUFreeRegLowering,
           BMUFreeImmLowering, BMUAllocRegionImmLowering,
           BMUFreeRegionImmLowering, BMUSetSegmLowering, BMUGetSegmLowering>(
          converter);
}

void mlir::configureBMULegalizeForExportTarget(ConversionTarget &target) {
  target.addIllegalDialect<bmu::BMUDialect>();
  // BMU intrinsic wrappers are legal (they survive to LLVM export).
  target.addLegalOp<
      UBufAllocRegIntrOp, CBufAllocRegIntrOp, CAAllocRegIntrOp,
      CBAllocRegIntrOp, CCAllocRegIntrOp, FBufAllocRegIntrOp, BTAllocRegIntrOp,
      UBufAllocImmIntrOp, CBufAllocImmIntrOp, CAAllocImmIntrOp,
      CBAllocImmIntrOp, CCAllocImmIntrOp, FBufAllocImmIntrOp, BTAllocImmIntrOp,
      UBufFreeRegIntrOp, CBufFreeRegIntrOp, CAFreeRegIntrOp, CBFreeRegIntrOp,
      CCFreeRegIntrOp, FBufFreeRegIntrOp, BTFreeRegIntrOp, UBufFreeImmIntrOp,
      CBufFreeImmIntrOp, CAFreeImmIntrOp, CBFreeImmIntrOp, CCFreeImmIntrOp,
      FBufFreeImmIntrOp, BTFreeImmIntrOp, SetSegmUbIntrOp, SetSegmL1IntrOp,
      SetSegmL0aIntrOp, SetSegmL0bIntrOp, SetSegmL0cIntrOp, SetSegmFbIntrOp,
      SetSegmBtIntrOp, GetSegmUbIntrOp, GetSegmL1IntrOp, GetSegmL0aIntrOp,
      GetSegmL0bIntrOp, GetSegmL0cIntrOp, GetSegmFbIntrOp, GetSegmBtIntrOp>();
}

namespace {

struct ConvertBMUToLLVMPass
    : public impl::ConvertBMUToLLVMBase<ConvertBMUToLLVMPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // BMU is an A6 feature, so the pass only applies to an A6 target. The
    // target is the one bishengir-compile got from `--target`, written into the
    // module as `hacc.target`; a module without a target (bare bishengir-opt)
    // is left to the A6 feature macro that compiled BMU in at all.
    if (!bmu::isBMUTargetSupported(module)) {
      std::optional<hacc::TargetDevice> device =
          hacc::utils::getTargetDevice(module);
      std::string deviceName =
          device.has_value()
              ? hacc::stringifyTargetDeviceEnum(device.value()).str()
              : std::string("<unknown>");
      module.emitError() << "the bmu dialect is an A6 feature, but the target "
                            "device is '"
                         << deviceName
                         << "', which is not an A6 (Ascend960) target; bmu "
                            "operations cannot be lowered for it";
      return signalPassFailure();
    }

    // The planning form of a region (`bmu.region_alloc` / `region_addr` /
    // `region_free`) is not lowered here: this pass consumes the materialized
    // form (`bmu.alloc_region_imm` / `free_region_imm`), because the offsets
    // and the fences have to be solved on the token form before the address
    // enters the data flow. The dialect is illegal as a whole, so a leftover
    // planning op would otherwise fail legalization with a generic message that
    // says nothing about the missing step.
    Operation *planningRegionOp = nullptr;
    module.walk([&](Operation *op) {
      if (isa<BMURegionAllocOp, BMURegionAddrOp, BMURegionFreeOp>(op)) {
        planningRegionOp = op;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (planningRegionOp) {
      planningRegionOp->emitError()
          << "the BMU region is still in its planning form; run "
             "`-hivm-bmu-materialize` first, so that bmu.region_alloc, "
             "bmu.region_addr and bmu.region_free become bmu.alloc_region_imm, "
             "arith.addi + hivm.hir.pointer_cast and bmu.free_region_imm";
      return signalPassFailure();
    }

    ConversionTarget target(getContext());
    configureBMULegalizeForExportTarget(target);
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    LLVMTypeConverter converter(&getContext());
    // BMU handles are memrefs in HIVM address spaces, so the converter must be
    // able to map `#hivm.address_space<...>` memory spaces to integer address
    // spaces; without this it rejects the handle type outright.
    mlir::hivm::populateHIVMAddressSpaceAttributeConversions(converter);

    RewritePatternSet patterns(&getContext());
    populateBMUToLLVMConversionPatterns(converter, patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createConvertBMUToLLVMPass() {
  return std::make_unique<ConvertBMUToLLVMPass>();
}
