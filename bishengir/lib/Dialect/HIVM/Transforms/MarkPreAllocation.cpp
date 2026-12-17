//===- MarkPreAllocation.cpp - Mark MTE2 DMA ops for ROB pre-allocation ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Propagates the function-level `hivm.pre_allocation` policy to the MTE2 DMA
// ops that support the hardware pre-allocation control bit. The per-op
// `pre_alloc` unit attribute is what lowering consumes; setting it from a
// single function-level knob keeps the frontends out of per-op details.
// Users may also drive the decision per op, with higher priority than the
// function-level policy and the global switch: `pre_alloc` forces the control
// bit on and `no_pre_alloc` forces it off. An op carrying neither attribute
// follows the automatic decision (opt-in policy / global switch).
//
// The ISA requires the following restrictions, implemented here for the
// automatic decision:
//  * No extra NOP/BARRIER is needed: a pre-allocated MTE2 already ignores
//    prior BAR/WAIT_FLAG/GET_BUF/BUF_ALLOC and defers the ROB->destination
//    write until the barrier is released.
//  * In a mix task, if AIC issues ND2NZ (MOV to L1) and AIV issues an NDDMA
//    load (GM->UB), pre-allocation must be disabled for both.
//  * If the MTE2 source buffer is produced by an earlier instruction (RAW),
//    pre-allocation must be disabled.
// Explicit per-op attributes have higher priority than the automatic decision
// (global switch / function policy), but the ISA restrictions above still
// apply to them because they are hardware requirements.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
#define GEN_PASS_DEF_MARKPREALLOCATION
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

constexpr StringLiteral kPreAllocationPolicyAttr = "hivm.pre_allocation";
constexpr StringLiteral kPreAllocationAttr = "pre_alloc";
constexpr StringLiteral kNoPreAllocationAttr = "no_pre_alloc";

/// Strip view-like ops to find the buffer a DMA actually reads from.
static Value getUnderlyingBuffer(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto op = dyn_cast<memref::SubViewOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<memref::ReinterpretCastOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<memref::CastOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<memref::CollapseShapeOp>(def))
      value = op.getSrc();
    else if (auto op = dyn_cast<memref::ExpandShapeOp>(def))
      value = op.getSrc();
    else if (auto op = dyn_cast<memref::ViewOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<memref::AssumeAlignmentOp>(def))
      value = op.getMemref();
    else
      break;
  }
  return value;
}

static std::optional<AddressSpace> getAddressSpace(Value value) {
  auto memref = dyn_cast<MemRefType>(value.getType());
  if (!memref)
    return std::nullopt;
  auto space = dyn_cast_or_null<AddressSpaceAttr>(memref.getMemorySpace());
  if (!space)
    return std::nullopt;
  return space.getAddressSpace();
}

static Value getDmaSource(Operation *op) {
  if (auto load = dyn_cast<LoadOp>(op))
    return load.getSrc();
  if (auto copy = dyn_cast<CopyOp>(op))
    return copy.getSrc();
  if (auto nd2nz = dyn_cast<ND2NZOp>(op))
    return nd2nz.getSrc();
  if (auto scale = dyn_cast<LoadMXScaleOp>(op))
    return scale.getSrc();
  if (auto nchw2nc1hwc0 = dyn_cast<NCHW2NC1HWC0Op>(op))
    return nchw2nc1hwc0.getSrc();
  if (auto nchw2c1hwnc0 = dyn_cast<NCHW2C1HWNC0Op>(op))
    return nchw2c1hwnc0.getSrc();
  return Value();
}

/// Returns true when the DMA reads a buffer that was already written in this
/// kernel (or is a workspace/output argument), i.e. the ISA's RAW case that
/// must not use pre-allocation.
static bool readsPreviousInstructionOutput(Operation *dma, func::FuncOp func,
                                           AliasAnalysis &aliases) {
  Value src = getDmaSource(dma);
  if (!src || !isa<MemRefType>(src.getType()))
    return false;

  Value base = getUnderlyingBuffer(src);
  if (auto blockArg = dyn_cast<BlockArgument>(base)) {
    if (blockArg.getOwner() != &func.getBody().front())
      return true;
    unsigned argIdx = blockArg.getArgNumber();
    auto argType = func.getArgAttrOfType<hacc::KernelArgTypeAttr>(
        argIdx, hacc::KernelArgTypeAttr::name);
    if (argType) {
      switch (argType.getArgType()) {
      case hacc::KernelArgType::kOutput:
      case hacc::KernelArgType::kInputAndOutput:
      case hacc::KernelArgType::kWorkspace:
      case hacc::KernelArgType::kSubWorkspace:
        return true;
      default:
        break;
      }
    }
    // Device-side signatures may describe outputs/inouts with tt.tensor_kind
    // instead of hacc.arg_type: 0 = input, 1 = output, 2 = inout.
    if (auto tensorKind =
            func.getArgAttrOfType<IntegerAttr>(argIdx, "tt.tensor_kind")) {
      if (tensorKind.getInt() != 0)
        return true;
    }
  } else if (Operation *def = base.getDefiningOp()) {
    // A fresh local allocation has no prior producer; any other producing op
    // means the data was computed by an earlier instruction.
    if (!isa<memref::AllocOp, memref::AllocaOp>(def))
      return true;
  }

  bool hasAliasingWrite = false;
  auto checkWritten = [&](Value written) -> bool {
    if (!written || !isa<MemRefType>(written.getType()))
      return false;
    return !aliases.alias(getUnderlyingBuffer(written), base).isNo();
  };
  func.walk([&](Operation *other) -> WalkResult {
    if (other == dma || hasAliasingWrite)
      return WalkResult::advance();
    // Some HIVM writers do not expose MemoryEffectOpInterface; handle the
    // common GM writers explicitly.
    if (auto store = dyn_cast<StoreOp>(other)) {
      if (checkWritten(store.getDst()))
        hasAliasingWrite = true;
    } else if (auto atomic = dyn_cast<AtomicRMWOp>(other)) {
      if (checkWritten(atomic.getDst()))
        hasAliasingWrite = true;
    } else if (auto copy = dyn_cast<CopyOp>(other)) {
      if (checkWritten(copy.getDst()))
        hasAliasingWrite = true;
    }
    if (hasAliasingWrite)
      return WalkResult::interrupt();
    auto effectOp = dyn_cast<MemoryEffectOpInterface>(other);
    if (!effectOp)
      return WalkResult::advance();
    SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> effects;
    effectOp.getEffects(effects);
    for (const auto &effect : effects) {
      if (!isa<MemoryEffects::Write>(effect.getEffect()))
        continue;
      if (checkWritten(effect.getValue())) {
        hasAliasingWrite = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return hasAliasingWrite;
}

/// Kernel name of a split mix function, e.g. `foo_mix_aic` -> `foo`.
static StringRef getKernelBaseName(func::FuncOp func) {
  StringRef name = func.getSymName();
  size_t mixPos = name.find("_mix_");
  return mixPos == StringRef::npos ? name : name.substr(0, mixPos);
}

/// True when one mix task (same kernel base name) uses both AIC ND2NZ
/// (MOV to L1) and an AIV NDDMA transfer (GM to UB). In that combination the
/// ISA forbids pre-allocation on both interfaces.
static bool hasNddmaUbAndNd2nzInMixTask(ModuleOp module,
                                        func::FuncOp currentFunc) {
  StringRef baseName = getKernelBaseName(currentFunc);
  bool hasAicNd2nz = false;
  bool hasAivNddmaUb = false;
  for (func::FuncOp func : module.getOps<func::FuncOp>()) {
    if (getKernelBaseName(func) != baseName)
      continue;
    auto coreType =
        func->getAttrOfType<TFuncCoreTypeAttr>(TFuncCoreTypeAttr::name);
    if (!coreType)
      continue;
    if (coreType.getFuncCoreType() == TFuncCoreType::AIC) {
      func.walk([&](ND2NZOp) { hasAicNd2nz = true; });
    } else if (coreType.getFuncCoreType() == TFuncCoreType::AIV) {
      func.walk([&](Operation *op) {
        if (auto load = dyn_cast<LoadOp>(op)) {
          if (getAddressSpace(load.getDst()) == AddressSpace::UB)
            hasAivNddmaUb = true;
        } else if (auto copy = dyn_cast<CopyOp>(op)) {
          if (getAddressSpace(copy.getSrc()) == AddressSpace::GM &&
              getAddressSpace(copy.getDst()) == AddressSpace::UB)
            hasAivNddmaUb = true;
        }
      });
    }
  }
  return hasAicNd2nz && hasAivNddmaUb;
}

struct MarkPreAllocationPass
    : public impl::MarkPreAllocationBase<MarkPreAllocationPass> {
  using MarkPreAllocationBase<MarkPreAllocationPass>::MarkPreAllocationBase;

  explicit MarkPreAllocationPass(const MarkPreAllocationOptions &options)
      : MarkPreAllocationBase(options) {}

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    bool globalEnable = enablePreAllocation;
    if (!globalEnable) {
      auto policy = func->getAttrOfType<BoolAttr>(kPreAllocationPolicyAttr);
      globalEnable = policy && policy.getValue();
    }

    // A per-op `no_pre_alloc` always wins, including over `pre_alloc`. When
    // the automatic decision is disabled there is nothing else to do.
    if (!globalEnable) {
      func.walk([&](Operation *op) {
        if (op->hasAttr(kNoPreAllocationAttr))
          op->removeAttr(kPreAllocationAttr);
      });
      return;
    }

    ModuleOp module = func->getParentOfType<ModuleOp>();
    const bool disableForMixNddmaUbNd2nz =
        module && hasNddmaUbAndNd2nzInMixTask(module, func);
    AliasAnalysis aliases(func);

    MLIRContext *ctx = func.getContext();
    auto preAllocAttr = UnitAttr::get(ctx);
    func.walk([&](Operation *op) {
      // Explicit per-op instructions have higher priority than the global
      // option; `no_pre_alloc` wins if both are present.
      if (op->hasAttr(kNoPreAllocationAttr)) {
        op->removeAttr(kPreAllocationAttr);
        return;
      }

      bool eligible =
          isa<ND2NZOp, LoadMXScaleOp, NCHW2NC1HWC0Op, NCHW2C1HWNC0Op>(op);
      if (isa<LoadOp, CopyOp>(op)) {
        Value dst = isa<LoadOp>(op) ? cast<LoadOp>(op).getDst()
                                    : cast<CopyOp>(op).getDst();
        eligible = getAddressSpace(dst) == AddressSpace::L1;
      }
      if (!eligible)
        return;
      // ISA: NDDMA(GM->UB) plus ND2NZ(L1) in one mix task disables both.
      if (disableForMixNddmaUbNd2nz && isa<ND2NZOp, LoadOp, CopyOp>(op)) {
        op->removeAttr(kPreAllocationAttr);
        return;
      }
      // ISA: a DMA whose source is produced by a previous instruction must
      // keep the control bit clear.
      if (readsPreviousInstructionOutput(op, func, aliases)) {
        op->removeAttr(kPreAllocationAttr);
        return;
      }
      // Preserve an explicit per-op opt-in.
      if (op->hasAttr(kPreAllocationAttr))
        return;
      op->setAttr(kPreAllocationAttr, preAllocAttr);
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createMarkPreAllocationPass() {
  return std::make_unique<MarkPreAllocationPass>();
}

std::unique_ptr<Pass>
mlir::hivm::createMarkPreAllocationPass(bool enablePreAllocation) {
  MarkPreAllocationOptions options;
  options.enablePreAllocation = enablePreAllocation;
  return std::make_unique<MarkPreAllocationPass>(options);
}
