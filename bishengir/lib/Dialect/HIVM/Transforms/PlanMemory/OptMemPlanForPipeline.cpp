//==- OptMemPlanForPipeline.cpp --Pipeline optimization for plan memory------=//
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

#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/OptMemPlanForPipeline.h"
#include "bishengir/Dialect/Utils/Util.h"

using namespace mlir;
using namespace mlir::detail;
using namespace mlir::hivm;

bool mlir::hivm::isLocalBufferForMemoryPlanning(
    std::optional<AddressSpaceAttr> space, bool enableMmadL0Planning) {
  if (!isLocalBuffer(space))
    return false;
  switch (space->getAddressSpace()) {
  case AddressSpace::L0A:
  case AddressSpace::L0B:
  case AddressSpace::BiasBUF:
    return enableMmadL0Planning;
  default:
    return true;
  }
}

void OptMemPlanForDma::build(func::FuncOp func, bool useMmadL0Planning) {
  this->enableMmadL0Planning = useMmadL0Planning;
  auto result = func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto implByScalarOp =
            dyn_cast<mlir::hivm::ImplByScalarOpInterface>(op)) {
      if (implByScalarOp.shouldLowerToScalarLoops()) {
        UpdateScalarBuffersForLowerToLoops(op);
        return WalkResult::advance();
      }
    }
    if (auto hivmStructuredOp = dyn_cast<HIVMStructuredOp>(op)) {
      auto hivmPipeOp = dyn_cast<hivm::OpPipeInterface>(op);
      assert(hivmPipeOp != nullptr);
      if (!hivmPipeOp.isSinglePipeOp()) {
        return WalkResult::skip();
      }
      if (failed(VerifyExistHivmPipe(hivmPipeOp))) {
        return WalkResult::interrupt();
      }
      if (hivmPipeOp.getPipe() == hivm::PIPE::PIPE_MTE2) {
        UpdatePipe2DmaBuffers(hivm::PIPE::PIPE_MTE2,
                              hivmStructuredOp.getDpsInits());
      } else if (hivmPipeOp.getPipe() == hivm::PIPE::PIPE_MTE3) {
        UpdatePipe2DmaBuffers(hivm::PIPE::PIPE_MTE3,
                              hivmStructuredOp.getDpsInputs());
      } else if (hivmPipeOp.getPipe() == hivm::PIPE::PIPE_FIX) {
        UpdatePipe2DmaBuffers(hivm::PIPE::PIPE_FIX,
                              hivmStructuredOp.getDpsInputs());
      }
    } else if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
      UpdateScalarBuffers(loadOp);
    } else if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
      UpdateScalarBuffers(storeOp);
    }
    return WalkResult::advance();
  });
  if (result == WalkResult::interrupt()) {
    llvm::report_fatal_error("OptMemPlanForLoop Traverse IR Failed! ");
  }
}

LogicalResult
OptMemPlanForDma::VerifyExistHivmPipe(hivm::OpPipeInterface hivmPipeOp) const {
  hivm::PIPE curPipe = hivmPipeOp.getPipe();
  if (curPipe == hivm::PIPE::PIPE_UNASSIGNED) {
    hivmPipeOp.getOperation()->emitError(
        "OptMemPlanForLoop failed to recognize hivmPipeOp! ");
    return failure();
  }
  return success();
}

void OptMemPlanForDma::UpdatePipe2DmaBuffers(hivm::PIPE pipe,
                                             SmallVector<Value> dpsOperand) {
  for (Value operand : dpsOperand) {
    auto memorySpaceAttr = GetBufferSpaceAttr(operand);
    if (!isLocalBufferForMemoryPlanning(memorySpaceAttr,
                                        enableMmadL0Planning)) {
      continue;
    }
    pipe2DmaBuffers[pipe].insert(utils::tracebackMemRef(operand));
  }
}

bool OptMemPlanForDma::IsDmaBuffer(hivm::PIPE pipe, const Value buf) const {
  auto it = pipe2DmaBuffers.find(pipe);
  return it != pipe2DmaBuffers.end() && it->second.contains(buf);
}

bool OptMemPlanForDma::IsDmaBuffer(const Value buf) const {
  return IsDmaBuffer(hivm::PIPE::PIPE_MTE2, buf) ||
         IsDmaBuffer(hivm::PIPE::PIPE_MTE3, buf) ||
         IsDmaBuffer(hivm::PIPE::PIPE_FIX, buf);
}

bool OptMemPlanForDma::BufferPipeConflict(const Value buf1,
                                          const Value buf2) const {
  if (IsScalarBuffer(buf1) && IsScalarBuffer(buf2)) {
    return false;
  }

  if (IsScalarBuffer(buf1) || IsScalarBuffer(buf2)) {
    return true;
  }

  if (IsDmaBuffer(buf1) || IsDmaBuffer(buf2)) {
    // Process the operation of ForOp as follows:
    // scf.for %arg4 = %c0 to %c1024 step %c128 ->
    //   alloca %allocA
    //   gm2ub(allocA, gm)
    //   ...
    //   alloca %allocB
    //   ub2gm(gm, allocB)
    // There is a conflict in the reuse of allocA and allocB here.
    // MTE3 and MTE3, MTE2 and MTE2 also have similar conflicts.
    return true;
  }
  return false;
}

template <typename OP>
typename std::enable_if<std::is_same_v<OP, memref::LoadOp> ||
                            std::is_same_v<OP, memref::StoreOp>,
                        void>::type
OptMemPlanForDma::UpdateScalarBuffers(OP op) {
  auto memorySpaceAttr = GetBufferSpaceAttr(op.getMemRef());
  if (!isLocalBufferForMemoryPlanning(memorySpaceAttr, enableMmadL0Planning)) {
    return;
  }
  ScalarBuffers.insert(utils::tracebackMemRef(op.getMemRef()));
}

bool OptMemPlanForDma::IsScalarBuffer(const Value buf) const {
  if (ScalarBuffers.empty()) {
    return false;
  }
  for (auto buffer : ScalarBuffers) {
    if (buffer == buf) {
      return true;
    }
  }
  return false;
}

void OptMemPlanForDma::UpdateScalarBuffersForLowerToLoops(Operation *op) {
  for (Value operand : op->getOperands()) {
    auto memorySpaceAttr = GetBufferSpaceAttr(operand);
    if (!isLocalBufferForMemoryPlanning(memorySpaceAttr,
                                        enableMmadL0Planning)) {
      continue;
    }
    ScalarBuffers.insert(utils::tracebackMemRef(operand));
  }
}
