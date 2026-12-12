//===- AscendUtility.h ------------------------------------------*- C++ -*-===//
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

#ifndef ASCEND_ANALYSIS_UTILITY_H
#define ASCEND_ANALYSIS_UTILITY_H

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include "triton/Analysis/Utility.h"

namespace mlir {
namespace triton {
namespace ascend {
class AscendReduceOpHelper : public ReduceOpHelper {
public:
  AscendReduceOpHelper(triton::ReduceOp op) : ReduceOpHelper(op) {}

  // The shape of the shared memory space needed for the reduction.
  SmallVector<unsigned> getScratchRepShape() override;

  // Check if prefer shared memory (UB) for reduction.
  bool isSharedMemoryReductionPreferred();

  // For ReduceWithinWarps reduction we may have multiple accumulators per thread
  // and we need to know how many for storage purposes if we end up using shared
  // memory space to do this.
  unsigned getAccumulatorCount();

  // Compute thread offset on reduction axis using the v3.7 removeStandardDim
  // approach, which correctly preserves lane basis ordering for SliceEncodingAttr.
  // This fixes the interleave calculation that v3.5's compose(transform) approach
  // can produce incorrectly.
  unsigned getCorrectedThreadOffsetOnReductionAxis();
};
} // namespace ascend
} // namespace triton
} // namespace mlir

#endif // ASCEND_ANALYSIS_UTILITY_H
