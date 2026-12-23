//===- MemRefExtToLLVM.cpp - MemRefExt to LLVM conversion ----------------===//
//
// Copyright 2026 Huawei Technologies Co., Ltd.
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

#include "bishengir/Conversion/MemRefExtToLLVM/MemRefExtToLLVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include <type_traits>

namespace mlir {
#define GEN_PASS_DEF_CONVERTMEMREFEXTTOLLVM
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace bishengir::memref_ext;

namespace {

template <typename Op>
struct ScalarAccessLowering : ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType type = op.getMemref().getType();

    Value ptr = this->getStridedElementPtr(
        op.getLoc(), type, adaptor.getMemref(), adaptor.getIndices(), rewriter);
    if constexpr (std::is_same_v<Op, LoadOp>)
      rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
          op, type.getElementType(), ptr, /*alignment=*/0, op.getVolatile_());
    else if constexpr (std::is_same_v<Op, StoreOp>)
      rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
          op, adaptor.getValue(), ptr, /*alignment=*/0, op.getVolatile_());
    else
      return failure();
    return success();
  }
};

struct ConvertMemRefExtToLLVM
    : public impl::ConvertMemRefExtToLLVMBase<ConvertMemRefExtToLLVM> {
  void runOnOperation() override {
    MLIRContext &ctx = getContext();
    LLVMTypeConverter converter(&ctx);
    hivm::populateHIVMAddressSpaceAttributeConversions(converter);
    RewritePatternSet patterns(&ctx);
    patterns.add<ScalarAccessLowering<LoadOp>, ScalarAccessLowering<StoreOp>>(
        converter);

    LLVMConversionTarget target(ctx);
    target.addIllegalOp<LoadOp, StoreOp>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createConvertMemRefExtToLLVMPass() {
  return std::make_unique<ConvertMemRefExtToLLVM>();
}
