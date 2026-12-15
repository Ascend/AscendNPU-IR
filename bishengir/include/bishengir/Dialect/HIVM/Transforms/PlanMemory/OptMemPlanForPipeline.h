//===- OptMemPlanForPipeline.h --Pipeline optimization for plan memory------==//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir {
namespace hivm {
#ifndef BISHENG_DIALECT_HIVM_OPT_MEM_PLAN_FOR_PIPELINE_H
#define BISHENG_DIALECT_HIVM_OPT_MEM_PLAN_FOR_PIPELINE_H

/// Filter local spaces by the function's planning policy. Classification stays
/// in isLocalBuffer; explicit L0A/L0B/BT planning requires standalone MMAD L0.
bool isLocalBufferForMemoryPlanning(std::optional<AddressSpaceAttr> space,
                                    bool enableMmadL0Planning);

class OptMemPlanForDma {
public:
  OptMemPlanForDma() = default;

  /// Main interface for OptMemPlanForDma.
  void build(func::FuncOp func, bool useMmadL0Planning);

  /// Check if buf1 and buf2 is dma and scalar pipe conflict.
  bool BufferPipeConflict(const Value buf1, const Value buf2) const;

  /// Is the current buffer used by pipe
  bool IsDmaBuffer(hivm::PIPE pipe, const Value buf) const;

  /// Is the current buffer used by DMA instructions.
  bool IsDmaBuffer(const Value buf) const;

  bool IsScalarBuffer(const Value buf) const;

private:
  bool enableMmadL0Planning = false;

  /// Verify that HIVMOpPipe has a pipe type.
  LogicalResult VerifyExistHivmPipe(hivm::OpPipeInterface hivmPipeOp) const;

  /// Update pipe2DmaBuffers Map.
  void UpdatePipe2DmaBuffers(hivm::PIPE, SmallVector<Value> dpsOperand);

  template <typename OP>
  typename std::enable_if<std::is_same_v<OP, memref::LoadOp> ||
                              std::is_same_v<OP, memref::StoreOp>,
                          void>::type
  UpdateScalarBuffers(OP op);

  void UpdateScalarBuffersForLowerToLoops(Operation *operands);

  /// Map from pipe types to sets of DMA buffers.
  DenseMap<hivm::PIPE, DenseSet<Value>> pipe2DmaBuffers;

  /// Buffer in Scalar.
  DenseSet<Value> ScalarBuffers;
};
} // namespace hivm
} // namespace mlir

#endif // BISHENG_DIALECT_HIVM_OPT_MEM_PLAN_FOR_PIPELINE_H
