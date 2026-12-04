//===--TargetInfo.h - TritonAscendGPU Target Info ---------------*- C++ -*-===//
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

#ifndef TRITON_CONVERSION_TRITONASCENDGPUTOLLVM_TARGETINFO_H
#define TRITON_CONVERSION_TRITONASCENDGPUTOLLVM_TARGETINFO_H

#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "nvidia/lib/TritonNVIDIAGPUToLLVM/TargetInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::ascend {

bool needsFP8ByteStorage(Type type);

class TargetInfo : public mlir::triton::NVIDIA::TargetInfo {
public:
  TargetInfo() : NVIDIA::TargetInfo(70, 73) {}

  Value getClusterCTAId(RewriterBase &rewriter, Location loc) const override;

  int getSharedAddressSpace() const override {
    return (int)ascend_dpx::AscendDPXAddressSpace::SHARED_MEM;
  }

  bool isCuda() const override { return false; }

  bool supportMaximumMinimum() const override { return false; }

  Value ballot(RewriterBase &, Location, Type, Value) const override {
    llvm::report_fatal_error("not implemented");
  }

  void barrier(Location, RewriterBase &, bool = false) const override;

  bool supportStMatrix() const override { return false; }
  bool supportLdMatrix() const override { return false; }

  void storeDShared(RewriterBase &rewriter, Location loc, Value ptr,
                    std::optional<Value> ctaId, Value val,
                    Value pred) const override;

  Value loadDShared(RewriterBase &rewriter, Location loc, Value ptr,
                    std::optional<Value> ctaId, Type loadTy, Value pred,
                    Operation *localLoadOp = nullptr) const override;

  void storeDGlobal(RewriterBase &rewriter, Location loc, Value ptr,
                    std::optional<Value> ctaId, Value val,
                    Value pred) const override;

  Value loadDGlobal(RewriterBase &rewriter, Location loc, Value ptr,
                    std::optional<Value> ctaId, Type loadTy, Value pred,
                    Operation *localLoadOp = nullptr) const override;

  Value shuffleXor(RewriterBase &, Location, Value, int) const override;

  Value shuffleUp(RewriterBase &, Location, Value, int) const override;

  Value shuffleIdx(RewriterBase &, Location, Value, int) const override;

  Value shuffleIdx(RewriterBase &, Location, Value, Value) const override;

  Value permute(RewriterBase &rewriter, Location loc, Value a, Value b,
                Value selector) const override {
    return rewriter.create<ascend_dpx::PermuteOp>(loc, a.getType(), b, a,
                                                  selector);
  }

  Value programId(RewriterBase &, Location, ModuleOp,
                  ProgramIDDim) const override {
    llvm::report_fatal_error("not implemented");
  }

  bool warpReduce(RewriterBase &rewriter, Location loc, SmallVector<Value> &acc,
                  triton::ReduceOp op, unsigned numLaneToReduce,
                  unsigned interleave) const override;

  std::string getMulhiFuncName(Type) const override {
    llvm::report_fatal_error("not implemented");
  }

  void printf(RewriterBase &, Value, int, ValueRange,
              ArrayRef<bool> = {}) const override {
    llvm::report_fatal_error("not implemented");
  }

  void printf(RewriterBase &, StringRef, ValueRange,
              ArrayRef<bool> = {}) const override {}

  int getAddressSpace(Attribute attr) const override {
    if (isa<triton::gpu::SharedMemorySpaceAttr>(attr))
      return (int)ascend_dpx::AscendDPXAddressSpace::SHARED_MEM;
    return 0;
  }

  bool supportVectorizedAtomics() const override { return false; }
};

} // namespace mlir::triton::ascend

#endif
