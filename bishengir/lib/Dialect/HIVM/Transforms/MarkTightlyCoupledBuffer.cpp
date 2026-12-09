//===- MarkTightlyCoupledBuffer.cpp ---------------------------------------===//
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
//
// Marks tightly-coupled L1/UB `memref.alloc` buffers in a MIX function with a
// `hivm.tightly_coupled_buffer` id. Candidates are discovered from
// `hivm.fixpipe` dst (UB alloc) and `hivm.copy` dst (L1/cbuf alloc) via
// `traceDefOps`. MIX function into its AIC/AIV copies so that both clones
// inherit identical ids; PlanMemory later relies on those ids to pair the
// AIC/AIV buffers at consistent offsets.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/TightlyCoupledBufferUtils.h"
#include "bishengir/Dialect/HIVM/Utils/ShapeRegistry.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DEF_MARKTIGHTLYCOUPLEDBUFFER
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-mark-tightly-coupled-buffer"

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct MarkTightlyCoupledBufferPass
    : public impl::MarkTightlyCoupledBufferBase<MarkTightlyCoupledBufferPass> {
  using Base::Base;
  void runOnOperation() override;
};

static void tryAddCandidateAlloc(memref::AllocOp allocOp,
                                 SmallVectorImpl<memref::AllocOp> &candidates) {
  if (!allocOp || llvm::is_contained(candidates, allocOp))
    return;
  candidates.push_back(allocOp);
}

// The dst may be an `arith.select` between two slot allocs (ping-pong
// double-buffer). Unwrap select operands before tracing so both slots are
// collected as TCB candidates. `traceDefOps` itself stays select-opaque for
// its other callers.
static void unwrapSelectDst(Value dst, SmallVectorImpl<Value> &dsts) {
  SmallVector<Value, 4> worklist{dst};
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (auto selectOp = v.getDefiningOp<arith::SelectOp>()) {
      worklist.push_back(selectOp.getTrueValue());
      worklist.push_back(selectOp.getFalseValue());
      continue;
    }
    dsts.push_back(v);
  }
}

static void collectAllocsFromDst(Value dst, AddressSpace requiredSpace,
                                 SmallVectorImpl<memref::AllocOp> &candidates) {
  SmallVector<Value, 4> tracedDsts;
  unwrapSelectDst(dst, tracedDsts);
  for (Value tracedDst : tracedDsts) {
    for (Operation *op : traceDefOps<memref::AllocOp>(tracedDst)) {
      auto allocOp = dyn_cast_or_null<memref::AllocOp>(op);
      if (!allocOp)
        continue;
      auto maybeMemrefAddressSpace =
          getOptionalHIVMAddressSpace(allocOp.getMemref().getType());
      if (maybeMemrefAddressSpace != requiredSpace)
        continue;
      tryAddCandidateAlloc(allocOp, candidates);
    }
  }
}

static void markTightlyCoupledBufferOnFunc(func::FuncOp func) {
  if (hacc::utils::isHost(func))
    return;

  // Collect already-used ids from every L1/UB alloc so newly assigned ids skip
  // reserved values even when those allocs are not fresh candidates.
  llvm::DenseSet<int64_t> usedIds;
  func.walk([&](memref::AllocOp allocOp) {
    if (!isL1OrUBAlloc(allocOp))
      return;
    if (auto id = getTightlyCoupledBufferId(allocOp))
      usedIds.insert(*id);
  });

  SmallVector<memref::AllocOp> candidateAllocs;
  func.walk([&](hivm::FixpipeOp fixpipeOp) {
    collectAllocsFromDst(fixpipeOp.getDst(), AddressSpace::UB, candidateAllocs);
  });
  func.walk([&](hivm::CopyOp copyOp) {
    collectAllocsFromDst(copyOp.getDst(), AddressSpace::L1, candidateAllocs);
  });
  // Device-print path: l12ub (CUBE) writes the UB alloc and debug (VECTOR)
  // reads it after split-mix-kernel. Mark it so PlanMemory can pair the two
  // sides at the same offset and the dead write on AIC survives DSE.
  func.walk([&](hivm::L12UBOp l12ubOp) {
    collectAllocsFromDst(l12ubOp.getDst(), AddressSpace::UB, candidateAllocs);
  });

  OpBuilder builder(func.getContext());
  for (memref::AllocOp allocOp : candidateAllocs) {
    if (getTightlyCoupledMark(allocOp.getMemref()).has_value())
      continue;
    int64_t newId = allocateNextTightlyCoupledId(usedIds);
    createTightlyCoupledBufferMark(builder, allocOp, newId);
  }
}

void MarkTightlyCoupledBufferPass::runOnOperation() {
  func::FuncOp func = getOperation();

  // Mark existing RegBase coupled transfers before splitting the two cores.
  // Transfer creation and its core-ratio policy are handled separately.
  ModuleOp moduleOp = func->getParentOfType<ModuleOp>();
  if (!moduleOp || !hacc::utils::supportsRegBaseVectorLowering(moduleOp))
    return;

  // Unregistered kernels keep master's early MarkTCB. Registered kernels skip
  // this run and take the PR 3160 infer/constantize/MarkTCB sequence later.
  if (this->skipRegisteredKernels &&
      allowLoopShapeHeuristics(this->bypassShapeRegistry, func.getName(),
                               this->enablePreload,
                               this->workspaceMultiBufferNum))
    return;

  markTightlyCoupledBufferOnFunc(func);
}

} // namespace

std::unique_ptr<Pass> mlir::hivm::createMarkTightlyCoupledBufferPass() {
  return std::make_unique<MarkTightlyCoupledBufferPass>();
}

std::unique_ptr<Pass> mlir::hivm::createMarkTightlyCoupledBufferPass(
    const MarkTightlyCoupledBufferOptions &options) {
  return std::make_unique<MarkTightlyCoupledBufferPass>(options);
}
