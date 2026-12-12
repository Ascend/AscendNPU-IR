//===- TargetInfo.h ---------------------------------------------*- C++ -*-===//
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

#ifndef PROTONGPU_TO_LLVM_TARGETINFO_ASCEND_H
#define PROTONGPU_TO_LLVM_TARGETINFO_ASCEND_H

#include "Conversion/ProtonGPUToLLVM/TargetInfoBase.h"
#include "bishengir/Conversion/TritonAscendGPUToLLVM/TargetInfo.h"

namespace mlir::triton::proton::gpu::ASCEND {
class TargetInfo : public mlir::triton::proton::gpu::TargetInfoBase {
public:
  explicit TargetInfo(const mlir::triton::ascend::TargetInfo &helper)
      : mlir::triton::proton::gpu::TargetInfoBase(helper) {}

  const mlir::triton::ascend::TargetInfo &getTritonTargetInfo() const override {
    return static_cast<const mlir::triton::ascend::TargetInfo &>(helper);
  }

  Value clock(ConversionPatternRewriter &rewriter, Location loc,
              bool isClock64) const override;

  Value processorId(ConversionPatternRewriter &rewriter,
                    Location loc) const override;

  int getAddressSpace(Attribute addressSpace) const override;

  int getIndexPtrAddrSpace() const override;

  ~TargetInfo() {}
};
} // namespace mlir::triton::proton::gpu::ASCEND

#endif // PROTONGPU_TO_LLVM_TARGETINFO_ASCEND_H
