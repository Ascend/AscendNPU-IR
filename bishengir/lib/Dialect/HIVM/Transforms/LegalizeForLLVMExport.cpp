//===- LegalizeForLLVMExport.cpp - Prepare HIVM for LLVM translation ------===//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/Sync/SyncCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Transforms.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <cstdint>
#include <string>
#include <type_traits>

using namespace mlir;
using namespace mlir::hivm;

#if !defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__) &&                          \
    !defined(__LLVM_MAJOR_VERSION_22_COMPATIBLE__)

using GetBlockIdxLowering =
    OneToOneConvertToLLVMPattern<GetBlockIdxOp, GetBlockIdxInstrOp>;

using GetBlockNumLowering =
    OneToOneConvertToLLVMPattern<GetBlockNumOp, GetBlockNumInstrOp>;

using GetSubBlockIdxLowering =
    OneToOneConvertToLLVMPattern<GetSubBlockIdxOp, GetSubBlockIdxInstrOp>;

using GetSubBlockNumLowering =
    OneToOneConvertToLLVMPattern<GetSubBlockNumOp, GetSubBlockNumInstrOp>;

using GetCoreIdLowering =
    OneToOneConvertToLLVMPattern<GetCoreIdOp, GetCoreIdInstrOp>;

using SetCondLowering = OneToOneConvertToLLVMPattern<SetCondOp, SetCondInstrOp>;

using GetNextTaskLowering =
    OneToOneConvertToLLVMPattern<GetNextTaskOp, GetNextTaskInstrOp>;

using WaitPrevTaskLowering =
    OneToOneConvertToLLVMPattern<WaitPrevTaskOp, WaitPrevTaskInstrOp>;

using GetCondTaskIdLowering =
    OneToOneConvertToLLVMPattern<GetCondTaskIdOp, GetCondTaskIdInstrOp>;

using SetCondTaskIdLowering =
    OneToOneConvertToLLVMPattern<SetCondTaskIdOp, SetCondTaskIdInstrOp>;

template <typename Op> LogicalResult convertToImmInstrOp(Op convertOp) {
  if (convertOp.getStaticEventId().has_value()) {
    return success();
  }

  if (convertOp.getDynamicEventId().getDefiningOp() &&
      dyn_cast<arith::ConstantOp>(
          convertOp.getDynamicEventId().getDefiningOp())) {
    return success();
  }

  return failure();
}

template <typename Op> LogicalResult convertToRegInstrOp(Op convertOp) {
  if (convertOp.getStaticEventId().has_value()) {
    return failure();
  }

  if (convertOp.getDynamicEventId().getDefiningOp() &&
      dyn_cast<arith::ConstantOp>(
          convertOp.getDynamicEventId().getDefiningOp())) {
    return failure();
  }

  return success();
}

template <typename Op, typename ImmT, typename RegT>
struct HIVMSetWaitFlagOpLowering : public ConvertOpToLLVMPattern<Op> {
  explicit HIVMSetWaitFlagOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<Op>(converter) {}

  LogicalResult
  matchAndRewrite(Op convertOp, typename Op::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // check valid operand
    auto loc = convertOp.getLoc();
    uint64_t setPipe = static_cast<uint64_t>(convertOp.getSetPipe().getPipe());
    uint64_t waitPipe =
        static_cast<uint64_t>(convertOp.getWaitPipe().getPipe());

    // convert SetFlagOp/WaitFlagOp to hivm.SET.FLAG.IMM/hivm.WAIT.FLAG.IMM when
    // eventId is an InterAttr or a value of arith.constant.
    if (succeeded(convertToImmInstrOp<Op>(convertOp))) {
      uint64_t eventId;
      if (convertOp.getStaticEventId().has_value()) {
        eventId =
            static_cast<uint64_t>(convertOp.getStaticEventId()->getEvent());
      } else {
        // convertToImmInstrOp guarantees event id is a constant op in this case
        eventId = static_cast<uint64_t>(
            cast<arith::ConstantIntOp>(
                convertOp.getDynamicEventId().getDefiningOp())
                .value());
      }
      auto result = rewriter.create<ImmT>(loc, setPipe, waitPipe, eventId);
      rewriter.replaceOp(convertOp, result);
      return success();
    }

    // convert SetFlagOp/WaitFlagOp to hivm.SET.FLAG.REG/hivm.WAIT.FLAG.REG when
    // eventId is a variable.
    if (succeeded(convertToRegInstrOp<Op>(convertOp))) {
      Value eventId = convertOp.getDynamicEventId();
      auto result = rewriter.create<RegT>(loc, setPipe, waitPipe, eventId);
      rewriter.replaceOp(convertOp, result);
      return success();
    }

    return failure();
  }
};

// TRY_WAIT hardware mode. Per the Ascend950 CCE instruction manual, mode 1
// queries the intra-block synchronization counter.
constexpr int64_t kTryWaitIntraBlockMode = 1;
static_assert(kTryWaitIntraBlockMode ==
                  static_cast<int64_t>(TryWaitSyncMode::INTRA_BLOCK),
              "TRY_WAIT mode must match the intra_block sync mode");

// CCE recognizes this intrinsic by name. Keep the declaration opaque to the
// local LLVM optimizer, which does not have CCE's intrinsic ID table.
struct HIVMTryWaitOpLowering : public ConvertOpToLLVMPattern<TryWaitOp> {
  using ConvertOpToLLVMPattern<TryWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(TryWaitOp op, TryWaitOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ModuleOp module = op->getParentOfType<ModuleOp>();
    // Only a confirmed native try_wait row permits the lowering. A missing
    // #hacc.target is Unknown, not an affirmative.
    if (!isNativeTryWaitCreate(op, op.getSyncMode()))
      return op.emitOpError(
          "is not natively supported on the enclosing target");

    constexpr StringLiteral name = "llvm.hivm.TRY.WAIT.mode";
    auto i64 = rewriter.getI64Type();
    auto type = LLVM::LLVMFunctionType::get(i64, {i64, i64});
    auto callee = module.lookupSymbol<LLVM::LLVMFuncOp>(name);
    if (callee && callee.getFunctionType() != type)
      return op.emitOpError("incompatible declaration of ") << name;
    if (!callee) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      callee = rewriter.create<LLVM::LLVMFuncOp>(op.getLoc(), name, type);
      // The declaration is introduced before mixed modules are split.
      callee->setAttr(TFuncCoreTypeAttr::name,
                      TFuncCoreTypeAttr::get(rewriter.getContext(),
                                             TFuncCoreType::AIC_OR_AIV));
    }

    Value flag = adaptor.getDynamicFlagId();
    if (auto id = op.getStaticFlagId())
      flag = rewriter.create<LLVM::ConstantOp>(
          op.getLoc(), i64, rewriter.getI64IntegerAttr(id->getInt()));
    Value mode = rewriter.create<LLVM::ConstantOp>(
        op.getLoc(), i64, rewriter.getI64IntegerAttr(kTryWaitIntraBlockMode));
    auto call = rewriter.create<LLVM::CallOp>(op.getLoc(), callee,
                                              ValueRange{flag, mode});
    rewriter.replaceOp(op, call.getResults());
    return success();
  }
};

template <typename Op, typename ImmOp, typename RegOp>
struct HIVMBufferSyncOpLowering : public ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Only a confirmed native buffer-sync row permits the lowering. A
    // missing #hacc.target is Unknown, not an affirmative.
    bool native;
    if constexpr (std::is_same_v<Op, GetBufOp>)
      native = isNativeGetBufCreate(op);
    else
      native = isNativeRlsBufCreate(op);
    if (!native)
      return op.emitOpError(
          "is not natively supported on the enclosing target");
    std::optional<int64_t> constantId;
    if (auto id = op.getStaticBufId())
      constantId = id->getInt();
    else if (auto constant =
                 op.getDynamicBufId()
                     .template getDefiningOp<arith::ConstantIntOp>())
      constantId = constant.value();
    auto pipe = static_cast<int64_t>(op.getPipe().getPipe());
    int64_t mode = op.getMode() ? 1 : 0;
    if (constantId)
      rewriter.replaceOpWithNewOp<ImmOp>(op, pipe, *constantId, mode);
    else
      rewriter.replaceOpWithNewOp<RegOp>(op, pipe, adaptor.getDynamicBufId(),
                                         mode);
    return success();
  }
};

struct HIVMPipeBarrierOpLowering
    : public ConvertOpToLLVMPattern<PipeBarrierOp> {
  explicit HIVMPipeBarrierOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<PipeBarrierOp>(converter) {}
  LogicalResult
  matchAndRewrite(PipeBarrierOp convertOp, PipeBarrierOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = convertOp.getLoc();
    uint64_t pipebarrier = static_cast<uint64_t>(convertOp.getPipe().getPipe());
    auto result = rewriter.create<PipeBarrierInstrOp>(loc, pipebarrier);

    rewriter.replaceOp(convertOp, result);
    return success();
  }
};

struct HIVMNopPipeOpLowering : public ConvertOpToLLVMPattern<NopPipeOp> {
  explicit HIVMNopPipeOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<NopPipeOp>(converter) {}
  LogicalResult
  matchAndRewrite(NopPipeOp convertOp, NopPipeOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = convertOp.getLoc();
    uint64_t pipe = static_cast<uint64_t>(convertOp.getPipe().getPipe());
    // There is no dedicated NOP intrinsic in the HIVM intrinsic set, so lower
    // the pipe NOP to a pipe barrier, which re-establishes the ordering on the
    // pipe without introducing data dependencies.
    auto result = rewriter.create<PipeBarrierInstrOp>(loc, pipe);
    rewriter.replaceOp(convertOp, result);
    return success();
  }
};

inline Value GetBlockSyncInstrConfig(ConversionPatternRewriter &rewriter,
                                     Location loc,
                                     const hivm::SyncBlockInstrMode mode,
                                     OpFoldResult flagID) {
  assert(mode >= hivm::SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION &&
         mode <= hivm::SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION &&
         "BlockSyncInstrMode is illegal");
  Value result;
  // Enable bit 0, synchronization mode in bits [5:4], flag in bits [11:8].
  if (auto attr = dyn_cast_if_present<Attribute>(flagID)) {
    auto eventAttr = llvm::cast<IntegerAttr>(attr);
#ifndef NDEBUG
    const int flagIdUpperBound = 1 << 8;
    assert(eventAttr.getInt() >= 0 && eventAttr.getInt() < flagIdUpperBound &&
           "FlagID is invalid");
#endif
    auto config = static_cast<uint64_t>(
        (0x0001 | ((static_cast<uint32_t>(mode) & 0x0f) << 4) |
         ((static_cast<uint64_t>(eventAttr.getInt()) & 0x0f) << 8)));
    auto i64Ty = rewriter.getI64Type();
    result = rewriter.create<LLVM::ConstantOp>(
        loc, i64Ty, rewriter.getIntegerAttr(i64Ty, config));
  } else {
    auto flagValue = llvm::dyn_cast<Value>(flagID);
    assert(flagValue);
    uint64_t staticPart = static_cast<uint64_t>(
        0x0001 | ((static_cast<uint32_t>(mode) & 0x0f) << 4));
    Value staticValue = rewriter.create<mlir::arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), staticPart);
    Value shift8 = rewriter.create<mlir::arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), 8);
    Value shiftFlagVal =
        rewriter.create<mlir::arith::ShLIOp>(loc, flagValue, shift8);
    result =
        rewriter.create<mlir::arith::OrIOp>(loc, staticValue, shiftFlagVal);
  }
  return result;
}

template <typename Op, typename ImmT, typename RegT>
struct LowerBlockSetWaitToIntraBlockSetWait {
  static Value getPairFlagId(Value originalFlagId, PatternRewriter &rewriter,
                             Location loc) {
    Value offsetConstant = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(util::INTRA_BLOCK_FLAG_ID_OFFSET));
    Value newValue =
        rewriter.create<LLVM::AddOp>(loc, originalFlagId, offsetConstant);
    return newValue;
  }
  static LogicalResult Lower(Op convertOp,
                             ConversionPatternRewriter &rewriter) {
    std::optional<uint64_t> flagId;
    auto loc = convertOp.getLoc();
    auto core = convertOp.getTcoreTypeAttr().getTcoretype();
    // The +16 partner addresses a second vector subcore. An explicit CV1:1
    // layout has no such receiver; retain paired signaling for other or
    // unspecified ratios. A5 CV1:1 takes its separate FFTS lowering below.
    auto func = convertOp->template getParentOfType<FunctionOpInterface>();
    auto ratio =
        func
            ? func->template getAttrOfType<TCoreRatioAttr>(TCoreRatioAttr::name)
            : TCoreRatioAttr{};
    bool needsPartner =
        !ratio || ratio.getCube() != 1 || ratio.getVector() != 1;
    uint64_t pipeVal;
    if (isa<SyncBlockSetOp>(convertOp)) {
      pipeVal = static_cast<uint64_t>(convertOp.getTpipeAttr().getPipe());
    } else {
      pipeVal = static_cast<uint64_t>(convertOp.getPipeAttr().getPipe());
    }
    if (convertOp.getStaticFlagId().has_value()) {
      flagId = static_cast<uint64_t>(convertOp.getStaticFlagId()->getInt());
    } else if (auto constOp = dyn_cast_if_present<arith::ConstantIntOp>(
                   convertOp.getDynamicFlagId().getDefiningOp())) {
      flagId = static_cast<uint64_t>(constOp.value());
    }
    if (flagId.has_value()) {
      if (core == TCoreType::CUBE && needsPartner) {
        rewriter.create<ImmT>(
            loc, pipeVal, flagId.value() + util::INTRA_BLOCK_FLAG_ID_OFFSET);
      }
      auto result = rewriter.create<ImmT>(loc, pipeVal, flagId.value());
      rewriter.replaceOp(convertOp, result);
      return success();
    }
    if (auto syncIdVal = convertOp.getDynamicFlagId()) {
      if (core == TCoreType::CUBE && needsPartner) {
        rewriter.create<RegT>(loc, pipeVal,
                              getPairFlagId(syncIdVal, rewriter, loc));
      }
      auto result = rewriter.create<RegT>(loc, pipeVal, syncIdVal);
      rewriter.replaceOp(convertOp, result);
      return success();
    }
    return failure();
  }
};

using LowerBlockSetToIntraBlockSet = LowerBlockSetWaitToIntraBlockSetWait<
    SyncBlockSetOp, SetIntraBlockImmInstrOp, SetIntraBlockRegInstrOp>;

using LowerBlockWaitToIntraBlockSet = LowerBlockSetWaitToIntraBlockSetWait<
    SyncBlockWaitOp, WaitIntraBlockImmInstrOp, WaitIntraBlockRegInstrOp>;

// On Ascend950, fall back to FFTS mode 2 for CV11 instead of direct intra-block
// instructions.
template <typename SyncOp> static bool needsFFTSIntraBlockSync(SyncOp op) {
  if (op.getTsyncInstrMode().getSyncInstrMode() !=
          SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION ||
      !hacc::utils::isAscend950(op->template getParentOfType<ModuleOp>()))
    return false;
  // Read the enclosing function's attributes from either func.func or llvm.func
  // while function and sync operations are being converted in the same pass.
  auto func = op->template getParentOfType<FunctionOpInterface>();
  auto ratio =
      func ? func->template getAttrOfType<TCoreRatioAttr>(TCoreRatioAttr::name)
           : TCoreRatioAttr{};
  return ratio && ratio.getCube() == 1 && ratio.getVector() == 1;
}

template <typename Op, typename ImmOp, typename RegOp>
struct HIVMIntraBlockSyncOpLowering : public ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hacc::utils::isAscend950(op->template getParentOfType<ModuleOp>()))
      return op.emitOpError("requires an Ascend950 target");
    auto pipe = static_cast<uint64_t>(op.getPipe().getPipe());
    std::optional<int64_t> constantId;
    if (auto id = op.getStaticSyncId())
      constantId = id->getInt();
    else if (auto constant =
                 op.getDynamicSyncId()
                     .template getDefiningOp<arith::ConstantIntOp>())
      constantId = constant.value();
    if (constantId) {
      rewriter.template replaceOpWithNewOp<ImmOp>(op, pipe, *constantId);
    } else {
      rewriter.template replaceOpWithNewOp<RegOp>(op, pipe,
                                                  adaptor.getDynamicSyncId());
    }
    return success();
  }
};

using HIVMIntraBlockSetOpLowering =
    HIVMIntraBlockSyncOpLowering<SyncIntraBlockSetOp, SetIntraBlockImmInstrOp,
                                 SetIntraBlockRegInstrOp>;
using HIVMIntraBlockWaitOpLowering =
    HIVMIntraBlockSyncOpLowering<SyncIntraBlockWaitOp, WaitIntraBlockImmInstrOp,
                                 WaitIntraBlockRegInstrOp>;

struct HIVMSetBlockSyncOpLowering
    : public ConvertOpToLLVMPattern<SyncBlockSetOp> {
  bool isRegBased;
  explicit HIVMSetBlockSyncOpLowering(LLVMTypeConverter &converter,
                                      bool isRegBased)
      : ConvertOpToLLVMPattern<SyncBlockSetOp>(converter),
        isRegBased(isRegBased) {}
  LogicalResult
  matchAndRewrite(SyncBlockSetOp convertOp, SyncBlockSetOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool useFFTSIntraBlock = needsFFTSIntraBlockSync(convertOp);
    if (isRegBased &&
        convertOp.getTsyncInstrMode().getSyncInstrMode() ==
            SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION &&
        !useFFTSIntraBlock) {
      return LowerBlockSetToIntraBlockSet::Lower(convertOp, rewriter);
    }
    auto loc = convertOp.getLoc();
    auto fftsBaseAddr = convertOp.getFftsBaseAddr();
    auto pipe = convertOp.getTpipeAttr().getPipe();
    if (useFFTSIntraBlock) {
      auto core = convertOp.getTcoreTypeAttr().getTcoretype();
      if (core != TCoreType::CUBE && core != TCoreType::VECTOR)
        return convertOp.emitOpError(
            "CV11 FFTS SET requires an explicit CUBE or VECTOR core type");
      if (pipe == PIPE::PIPE_ALL)
        return convertOp.emitOpError("CV11 FFTS SET does not support PIPE_ALL");
      if (pipe == PIPE::PIPE_S) {
        // FFTS SET cannot issue on PIPE_S. Emit a PIPE_ALL barrier, then send
        // the notification on FIX for Cube or MTE3 for Vector.
        // TODO: Confidence is low that this correctly simulates PIPE_S SET.
        // Verify the required ordering and whether PIPE_ALL is appropriate.
        rewriter.create<PipeBarrierInstrOp>(
            loc, static_cast<uint64_t>(PIPE::PIPE_ALL));
        pipe = core == TCoreType::CUBE ? PIPE::PIPE_FIX : PIPE::PIPE_MTE3;
      }
    }
    uint64_t pipeVal = static_cast<uint64_t>(pipe);
    auto configVal = GetBlockSyncInstrConfig(
        rewriter, loc, convertOp.getTsyncInstrMode().getSyncInstrMode(),
        convertOp.getFlagId());
    if (isRegBased) {
      if (fftsBaseAddr) {
        rewriter.create<SetFftsBaseAddrInstrOp>(loc, fftsBaseAddr);
      }
      auto result =
          rewriter.create<SetCrossCoreInstrOp>(loc, pipeVal, configVal);
      rewriter.replaceOp(convertOp, result);
    } else {
      if (!fftsBaseAddr) {
        llvm::report_fatal_error(
            "didn't find ffts base addr in hivm::SyncBlockSetOp");
      }
      if (pipeVal == 0) {
        unsigned addrSpaceInt =
            static_cast<unsigned>(mlir::hivm::AddressSpace::GM);
        Type pType =
            LLVM::LLVMPointerType::get(rewriter.getContext(), addrSpaceInt);
        Value fftsBaseAddrInPtrType =
            rewriter.create<LLVM::IntToPtrOp>(loc, pType, fftsBaseAddr);

        auto i64Ty = rewriter.getI64Type();
        auto offset = rewriter.create<LLVM::ConstantOp>(
            loc, i64Ty, rewriter.getIntegerAttr(i64Ty, 0));
        auto result = rewriter.create<StoreDevS64InstrOp>(
            loc, configVal, fftsBaseAddrInPtrType, offset);
        rewriter.replaceOp(convertOp, result);
      } else {
        auto result =
            rewriter.create<SetCrossCoreInstrOp>(loc, pipeVal, configVal);
        rewriter.replaceOp(convertOp, result);
      }
    }
    return success();
  }
};

struct HIVMWaitBlockSyncOpLowering
    : public ConvertOpToLLVMPattern<SyncBlockWaitOp> {
  explicit HIVMWaitBlockSyncOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<SyncBlockWaitOp>(converter) {}
  LogicalResult
  matchAndRewrite(SyncBlockWaitOp convertOp, SyncBlockWaitOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto i64Ty = rewriter.getI64Type();
    auto loc = convertOp.getLoc();
    Value eventID;
    auto blockSyncID = convertOp.getFlagId();
    if (auto attr = dyn_cast_if_present<Attribute>(blockSyncID)) {
      auto eventAttr = llvm::cast<IntegerAttr>(attr);
      eventID = rewriter.create<LLVM::ConstantOp>(
          loc, i64Ty, rewriter.getIntegerAttr(i64Ty, eventAttr.getInt()));
    } else {
      auto val = llvm::dyn_cast<Value>(blockSyncID);
      assert(val);
      eventID = val;
    }
    auto result = rewriter.create<WaitFlagDevInstrOp>(loc, eventID);
    rewriter.replaceOp(convertOp, result);
    return success();
  }
};

struct HIVMWaitBlockSyncPipeOpLowering
    : public ConvertOpToLLVMPattern<SyncBlockWaitOp> {
  explicit HIVMWaitBlockSyncPipeOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<SyncBlockWaitOp>(converter) {}
  LogicalResult
  matchAndRewrite(SyncBlockWaitOp convertOp, SyncBlockWaitOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool useFFTSIntraBlock = needsFFTSIntraBlockSync(convertOp);
    if (convertOp.getTsyncInstrMode().getSyncInstrMode() ==
            SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION &&
        !useFFTSIntraBlock) {
      return LowerBlockWaitToIntraBlockSet::Lower(convertOp, rewriter);
    }
    auto loc = convertOp.getLoc();
    // WAIT uses the receiver's pipe directly, including PIPE_S.
    auto pipe = convertOp.getPipeAttr().getPipe();
    if (useFFTSIntraBlock && pipe == PIPE::PIPE_ALL)
      return convertOp.emitOpError("CV11 FFTS WAIT does not support PIPE_ALL");
    uint64_t pipeVal = static_cast<uint64_t>(pipe);
    std::optional<uint64_t> flagId;
    if (convertOp.getStaticFlagId().has_value()) {
      flagId = static_cast<uint64_t>(convertOp.getStaticFlagId()->getInt());
    } else if (auto constOp = dyn_cast_if_present<arith::ConstantIntOp>(
                   convertOp.getDynamicFlagId().getDefiningOp())) {
      flagId = static_cast<uint64_t>(constOp.value());
    }
    if (flagId.has_value()) {
      // convert SyncBlockWaitOp to hivm.WAIT.FLAG.DEV.PIPE.IMM when eventId
      // is an InterAttr or a result of arith.constant.
      auto result = rewriter.create<WaitFlagDevPipeImmInstrOp>(loc, pipeVal,
                                                               flagId.value());
      rewriter.replaceOp(convertOp, result);
      return success();
    } else if (auto flagIdVal = convertOp.getDynamicFlagId()) {
      // convert SyncBlockWaitOp to hivm.WAIT.FLAG.DEV.PIPE.REG when eventId
      // is a variable.
      auto result =
          rewriter.create<WaitFlagDevPipeRegInstrOp>(loc, pipeVal, flagIdVal);
      rewriter.replaceOp(convertOp, result);
      return success();
    }
    return failure();
  }
};

struct HIVMSetFFTSBaseAddrOpLowering
    : public ConvertOpToLLVMPattern<SetFFTSBaseAddrOp> {
  explicit HIVMSetFFTSBaseAddrOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<SetFFTSBaseAddrOp>(converter) {}
  LogicalResult
  matchAndRewrite(SetFFTSBaseAddrOp convertOp, SetFFTSBaseAddrOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = convertOp.getLoc();
    auto fftsBaseAddr = convertOp.getFftsBaseAddr();

    rewriter.replaceOp(
        convertOp, rewriter.create<SetFftsBaseAddrInstrOp>(loc, fftsBaseAddr));
    return success();
  }
};

struct HIVMSetMaskNormOpLowering
    : public ConvertOpToLLVMPattern<SetMaskNormOp> {
  explicit HIVMSetMaskNormOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<SetMaskNormOp>(converter) {}
  LogicalResult
  matchAndRewrite(SetMaskNormOp setMaskNormOp, SetMaskNormOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = setMaskNormOp.getLoc();
    Type i64 = rewriter.getI64Type();
    Value ctrl = rewriter.create<GetCtrlInstrOp>(loc, i64);
    Value cst = rewriter.create<LLVM::ConstantOp>(loc, i64, MaskControlBit);
    Value sVal = rewriter.create<SBitSet0InstrOp>(loc, i64, ctrl, cst);
    rewriter.replaceOp(setMaskNormOp,
                       rewriter.create<SetCtrlInstrOp>(loc, sVal));
    return success();
  }
};

struct HIVMSetCtrlOpLowering : public ConvertOpToLLVMPattern<SetCtrlOp> {
  explicit HIVMSetCtrlOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<SetCtrlOp>(converter) {}
  LogicalResult
  matchAndRewrite(SetCtrlOp setCtrlOp, SetCtrlOp::Adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = setCtrlOp.getLoc();
    Type i64 = rewriter.getI64Type();
    Value ctrl = rewriter.create<GetCtrlInstrOp>(loc, i64);
    Value idx = rewriter.create<LLVM::ConstantOp>(loc, i64, setCtrlOp.getIdx());
    Value sVal;
    if (setCtrlOp.getEnable()) {
      sVal = rewriter.create<SBitSet1InstrOp>(loc, i64, ctrl, idx);
    } else {
      sVal = rewriter.create<SBitSet0InstrOp>(loc, i64, ctrl, idx);
    }
    rewriter.replaceOp(setCtrlOp, rewriter.create<SetCtrlInstrOp>(loc, sVal));
    return success();
  }
};

struct HIVMDCCIDstOpLowering : public ConvertOpToLLVMPattern<DCCIOp> {
  explicit HIVMDCCIDstOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<DCCIOp>(converter) {}
  Value createBufferPtr(ConversionPatternRewriter &rewriter, Location loc,
                        Value llvmStructVal, Value memrefVal) const {
    Value base;
    if (memrefVal != nullptr) {
      MemRefDescriptor memRefDescriptor((llvmStructVal));
      auto origMemrefType = dyn_cast<MemRefType>((memrefVal).getType());
      base = memRefDescriptor.bufferPtr(rewriter, loc, *getTypeConverter(),
                                        origMemrefType);
    } else {
      unsigned addrSpaceInt =
          static_cast<unsigned>(mlir::hivm::AddressSpace::GM);
      auto nullMemrefType =
          MemRefType::get({}, rewriter.getI64Type(), AffineMap{},
                          rewriter.getI64IntegerAttr(addrSpaceInt));
      Type pType =
          LLVM::LLVMPointerType::get(rewriter.getContext(), addrSpaceInt);
      Value baseCst =
          rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(), 0);
      Value allocatedPtr =
          rewriter.create<LLVM::IntToPtrOp>(loc, pType, baseCst);
      MemRefDescriptor descriptor = createMemRefDescriptor(
          loc, nullMemrefType, allocatedPtr, allocatedPtr, {}, {}, rewriter);
      base = descriptor.bufferPtr(rewriter, loc, *getTypeConverter(),
                                  nullMemrefType);
    }
    return base;
  }

  LogicalResult
  matchAndRewrite(DCCIOp dcciOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto loc = dcciOp->getLoc();
    auto dcciMode = dcciOp.getMode();
    auto dataCacheKind = dcciOp.getDataCacheKind();
    Value dcciModeVal = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(), static_cast<int64_t>(dcciMode));
    Value dataCacheKindVal = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(), static_cast<int64_t>(dataCacheKind));

    auto memrefVal = dcciOp.getPtr();

    auto hivmAddrSpace = mlir::hivm::AddressSpace::GM;
    if (memrefVal) {
      hivmAddrSpace = getHIVMAddressSpace(memrefVal.getType());
    }

    Value base = createBufferPtr(rewriter, loc, adaptor.getPtr(), memrefVal);

    switch (hivmAddrSpace) {
    case mlir::hivm::AddressSpace::UB:
      rewriter.replaceOp(dcciOp, rewriter.create<DCCIDstUBInstrOp>(
                                     loc, base, dcciModeVal, dataCacheKindVal));
      break;
    case mlir::hivm::AddressSpace::GM:
      rewriter.replaceOp(dcciOp, rewriter.create<DCCIDstInstrOp>(
                                     loc, base, dcciModeVal, dataCacheKindVal));
      break;
    default:
      llvm_unreachable("should not expect address space other than UB and GM");
      break;
    }
    return success();
  }
};

template <typename Op>
struct ScalarAtomicLowering : public ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hacc::utils::isAscend950(op->template getParentOfType<ModuleOp>()))
      return op.emitOpError(
          "scalar atomic currently requires an Ascend950 target");
    auto loc = op.getLoc();
    auto memref = cast<MemRefType>(op.getDst().getType());
    if (getOptionalHIVMAddressSpace(memref) != AddressSpace::GM)
      return op.emitOpError("requires a GM memref at LLVM lowering");
    Value ptr = this->getStridedElementPtr(loc, memref, adaptor.getDst(),
                                           adaptor.getIndices(), rewriter);
    Type type = op.getOld().getType();
    constexpr bool cas = std::is_same_v<Op, ScalarAtomicCasOp>;
    constexpr bool exchange = std::is_same_v<Op, ScalarAtomicXchgOp>;
    constexpr bool bitwise = cas || exchange;
    Type intrinsicType =
        bitwise ? rewriter.getIntegerType(type.getIntOrFloatBitWidth()) : type;
    auto bits = [&](Value value) -> Value {
      if (value.getType() == intrinsicType)
        return value;
      return rewriter.create<LLVM::BitcastOp>(loc, intrinsicType, value);
    };
    std::string operation;
    if constexpr (cas)
      operation = "CAS";
    else if constexpr (exchange)
      operation = "EXCH";
    else if constexpr (std::is_same_v<Op, ScalarAtomicAddOp>)
      operation = "ADD";
    else if constexpr (std::is_same_v<Op, ScalarAtomicMaxOp>)
      operation = "MAX";
    else
      operation = "MIN";
    bool isUnsigned = bitwise;
    if constexpr (!cas)
      isUnsigned |= op.getIsUnsigned();
    std::string dtype = type.isF32() && !bitwise
                            ? "fp32"
                            : (isUnsigned ? "u" : "s") +
                                  std::to_string(type.getIntOrFloatBitWidth());
    SmallVector<Value> args{ptr};
    if constexpr (cas) {
      args.push_back(bits(adaptor.getExpected()));
      args.push_back(bits(adaptor.getDesired()));
    } else {
      args.push_back(bits(adaptor.getValue()));
    }
    args.push_back(rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0)));
    Value old = rewriter
                    .create<LLVM::CallIntrinsicOp>(
                        loc, TypeRange{intrinsicType},
                        rewriter.getStringAttr("llvm.hivm.atom." + operation +
                                               ".G." + dtype),
                        args)
                    .getResult(0);
    if (old.getType() != type)
      old = rewriter.create<LLVM::BitcastOp>(loc, type, old);
    rewriter.replaceOp(op, old);
    return success();
  }
};

struct LoadScalarOpLowering : public ConvertOpToLLVMPattern<LLVM::LoadOp> {
  explicit LoadScalarOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<LLVM::LoadOp>(converter) {}

  LogicalResult
  matchAndRewrite(LLVM::LoadOp load, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!load.getOperation()->hasAttr(kDisableDCacheAttr)) {
      return failure();
    }
    Type loadType = load.getType();
    if (!loadType.isIntOrFloat())
      return failure();
    if (load.getAddr().getType().getAddressSpace() != 1)
      return failure();
    rewriter.replaceOpWithNewOp<LoadScalarOp>(load, load.getResult().getType(),
                                              load.getAddr());
    return success();
  }
};

namespace {
/// The scalar store intrinsic takes a 64-bit register. Its suffix selects
/// the actual memory width, including for floating-point bit patterns.
struct StoreScalarOpLowering : ConvertOpToLLVMPattern<LLVM::StoreOp> {
  using ConvertOpToLLVMPattern<LLVM::StoreOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(LLVM::StoreOp store, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TLA attaches this marker only to GM stores that bypass DCache.
    if (!store->hasAttr(kDisableDCacheAttr))
      return failure();
    Value value = adaptor.getValue();
    Type type = value.getType();
    if (!type.isIntOrFloat())
      return failure();
    unsigned width = type.getIntOrFloatBitWidth();
    if (width != 8 && width != 16 && width != 32 && width != 64)
      return failure();

    Location loc = store.getLoc();
    Value addr = adaptor.getAddr();
    auto bits = rewriter.getIntegerType(width);
    if (type != bits)
      value = rewriter.create<LLVM::BitcastOp>(loc, bits, value);
    Type i64 = rewriter.getI64Type();
    if (width < 64)
      value = rewriter.create<LLVM::ZExtOp>(loc, i64, value);
    Value zero = rewriter.create<LLVM::ConstantOp>(loc, i64, 0);
    auto name = "llvm.hivm.ST.DEV.u" + std::to_string(width);
    auto fn = LLVM::lookupOrCreateFn(
        store->getParentOfType<ModuleOp>(), name, {i64, addr.getType(), i64},
        LLVM::LLVMVoidType::get(rewriter.getContext()));
    // Intrinsic declarations are shared by both halves of a MIX module.
    fn->setAttr(TFuncCoreTypeAttr::name,
                TFuncCoreTypeAttr::get(rewriter.getContext(),
                                       TFuncCoreType::AIC_OR_AIV));
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(store, fn,
                                              ValueRange{value, addr, zero});
    return success();
  }
};
} // namespace

using HIVMSetFlagOpLowering =
    HIVMSetWaitFlagOpLowering<SetFlagOp, SetFlagImmInstrOp, SetFlagRegInstrOp>;
using HIVMWaitFlagOpLowering =
    HIVMSetWaitFlagOpLowering<WaitFlagOp, WaitFlagImmInstrOp,
                              WaitFlagRegInstrOp>;

/// Populate the given list with patterns that convert from HIVM to LLVM.
void mlir::populateHIVMLegalizeForLLVMExportPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    bool isRegBased) {
  // Populate conversion patterns
  // clang-format off
  patterns.add<GetBlockIdxLowering, GetBlockNumLowering,
               GetSubBlockIdxLowering, GetSubBlockNumLowering,
               GetCoreIdLowering, SetCondLowering,
               GetNextTaskLowering, WaitPrevTaskLowering,
               GetCondTaskIdLowering, SetCondTaskIdLowering,
               HIVMSetFlagOpLowering,
               HIVMWaitFlagOpLowering,
               HIVMPipeBarrierOpLowering,
               HIVMNopPipeOpLowering,
               HIVMTryWaitOpLowering,
               HIVMBufferSyncOpLowering<GetBufOp, GetBufImmInstrOp,
                                        GetBufRegInstrOp>,
               HIVMBufferSyncOpLowering<RlsBufOp, RlsBufImmInstrOp,
                                        RlsBufRegInstrOp>,
               HIVMIntraBlockSetOpLowering,
               HIVMIntraBlockWaitOpLowering,
               HIVMSetFFTSBaseAddrOpLowering,
               HIVMSetMaskNormOpLowering,
               HIVMSetCtrlOpLowering,
               HIVMDCCIDstOpLowering,
               ScalarAtomicLowering<ScalarAtomicCasOp>,
               ScalarAtomicLowering<ScalarAtomicXchgOp>,
               ScalarAtomicLowering<ScalarAtomicAddOp>,
               ScalarAtomicLowering<ScalarAtomicMaxOp>,
               ScalarAtomicLowering<ScalarAtomicMinOp>,
               LoadScalarOpLowering, StoreScalarOpLowering
  >(converter);
  patterns.add<HIVMSetBlockSyncOpLowering>(converter, isRegBased);
  // clang-format on
  if (isRegBased) {
    patterns.add<HIVMWaitBlockSyncPipeOpLowering>(converter);
  } else {
    patterns.add<HIVMWaitBlockSyncOpLowering>(converter);
  }
}

void mlir::configureHIVMLegalizeForExportTarget(LLVMConversionTarget &target) {
  // clang-format off

  target.addLegalOp<StoreDevS64InstrOp>(); // needed for A3 sync code generation
  target.addLegalOp<GetBlockIdxInstrOp>();
  target.addLegalOp<GetBlockNumInstrOp>();
  target.addLegalOp<GetSubBlockIdxInstrOp>();
  target.addLegalOp<GetSubBlockNumInstrOp>();
  target.addLegalOp<GetCoreIdInstrOp>();
  target.addLegalOp<SetCondInstrOp>();
  target.addLegalOp<GetNextTaskInstrOp>();
  target.addLegalOp<WaitPrevTaskInstrOp>();
  target.addLegalOp<GetCondTaskIdInstrOp>();
  target.addLegalOp<SetCondTaskIdInstrOp>();
  target.addLegalOp<SetFlagImmInstrOp>();
  target.addLegalOp<WaitFlagImmInstrOp>();
  target.addLegalOp<SetFlagRegInstrOp>();
  target.addLegalOp<WaitFlagRegInstrOp>();
  target.addLegalOp<PipeBarrierInstrOp>();
  target.addLegalOp<SetCrossCoreInstrOp>();
  target.addLegalOp<SetFftsBaseAddrInstrOp>();
  target.addLegalOp<WaitFlagDevInstrOp>();
  target.addLegalOp<WaitFlagDevPipeImmInstrOp>();
  target.addLegalOp<WaitFlagDevPipeRegInstrOp>();
  target.addLegalOp<SetMaskNormInstrOp>();
  target.addLegalOp<GetCtrlInstrOp>();
  target.addLegalOp<SBitSet0InstrOp>();
  target.addLegalOp<SBitSet1InstrOp>();
  target.addLegalOp<SetCtrlInstrOp>();
  target.addLegalOp<DCCIDstInstrOp>();
  target.addLegalOp<DCCIDstUBInstrOp>();
  target.addLegalOp<SetIntraBlockRegInstrOp>();
  target.addLegalOp<SetIntraBlockImmInstrOp>();
  target.addLegalOp<GetBufImmInstrOp, GetBufRegInstrOp, RlsBufImmInstrOp,
                    RlsBufRegInstrOp>();
  target.addLegalOp<WaitIntraBlockRegInstrOp>();
  target.addLegalOp<WaitIntraBlockImmInstrOp>();
  target.addLegalOp<LoadScalarOp>();
  // clang-format on
  target.addDynamicallyLegalOp<LLVM::LoadOp>([](LLVM::LoadOp load) {
    return !load.getOperation()->hasAttr("disableDCache");
  });
  target.addDynamicallyLegalOp<LLVM::StoreOp>(
      [](LLVM::StoreOp store) { return !store->hasAttr(kDisableDCacheAttr); });
}

#else // LLVM 20/22 compatibility shims: instr ops are not built.

void mlir::populateHIVMLegalizeForLLVMExportPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    bool isRegBased) {}

void mlir::configureHIVMLegalizeForExportTarget(LLVMConversionTarget &target) {}

#endif // !__LLVM_MAJOR_VERSION_20_COMPATIBLE__ &&
       // !__LLVM_MAJOR_VERSION_22_COMPATIBLE__
