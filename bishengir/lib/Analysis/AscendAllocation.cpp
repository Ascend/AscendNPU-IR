//===- AscendAllocation.cpp -------------------------------------*- C++ -*-===//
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

#include "bishengir/Analysis/AscendAllocation.h"
#include "bishengir/Analysis/AscendUtility.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"

#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#define DEBUG_TYPE "allocation-shared-memory"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::triton::ascend {

// Check if allocated shared memory size overflow.
void AscendAllocationSharedMemCheckFn(Operation* op, int allocatedSharedMemorySize) {
  LDBG("Check if shared memory allocation size beyond max of memory capacity ---");

  auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
  if (!moduleOp) {
    LDBG("module op not found. Skip checking.");
    return;
  }

  // Shared memory capacity allowed for simt-vf.
  int sharedMemoryCapacity = 0;

  // The module attribute specified for shared memory capacity size.
  constexpr static char AttrShared[] = "ttg.shared";

  if (auto sharedMemAttr = moduleOp->getAttr(AttrShared)) {
    if (auto intAttr = dyn_cast<mlir::IntegerAttr>(sharedMemAttr)) {
      sharedMemoryCapacity = intAttr.getInt();
    } else {
      moduleOp->emitError() << AttrShared << " must be an IntegerAttr, but got: "
        << sharedMemAttr;
      return;
    }
  } else {
    LDBG(Twine(AttrShared) + " attribute missing. Skip checking.");
    return;
  }

  if (sharedMemoryCapacity < 0) {
    moduleOp->emitError() << AttrShared << " must be non-negative, got "
      << sharedMemoryCapacity;
    return;
  } else if (sharedMemoryCapacity == 0) {
    LDBG("shared memory capacity is unknown. Skip checking.");
    return;
  }

  // actual allocated memory will be superBlockFactor *
  // allocatedSharedMemorySize
  // if superBlockFactor = 1 this indicates superblocking is disabled
  int superBlockFactor = 1;
  if (auto superBlockFactorAttr = moduleOp->getAttrOfType<IntegerAttr>(
          triton::gpu::AttrSuperBlockFactor))
    superBlockFactor = superBlockFactorAttr.getUInt();

  if (superBlockFactor > 1) {
    // Round up to the next multiple of 16
    allocatedSharedMemorySize = (allocatedSharedMemorySize - 1) / 16 * 16 + 16;
    allocatedSharedMemorySize *= superBlockFactor;
  }

  if (allocatedSharedMemorySize > sharedMemoryCapacity)
    llvm::report_fatal_error("UB overflow, requires at least "
        + Twine(allocatedSharedMemorySize) + " bytes while only "
        + Twine(sharedMemoryCapacity) + " bytes available!");

  LDBG("Check PASS. Allocated: " + Twine(allocatedSharedMemorySize)
       + ", available: " + Twine(sharedMemoryCapacity));
}

unsigned AscendAllocationAnalysisScratchSizeFn(Operation *op) {
  if (auto reduceOp = dyn_cast<ReduceOp>(op)) {
    AscendReduceOpHelper helper(reduceOp);
    return helper.getScratchSizeInBytes();
  }

  return defaultAllocationAnalysisScratchSizeFn(op);
}

} // namespace mlir::triton::ascend
