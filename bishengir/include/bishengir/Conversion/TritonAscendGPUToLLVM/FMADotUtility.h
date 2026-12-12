//===-----------------------FMADotUtility.h ------------------------------===//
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

#ifndef TRITON_CONVERSION_TRITONASCENDGPUTOLLVM_FMA_DOT_UTILITY_H
#define TRITON_CONVERSION_TRITONASCENDGPUTOLLVM_FMA_DOT_UTILITY_H

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::ascend {

/// Abstract interface for scalar multiplication of Value vectors.
///
/// Enable generation of hardware specific code in different backends.
class FMAVectorMultiplier {
public:
  /// \returns scalar product of two arrays, plus c: a·b + c
  virtual Value multiplyVectors(const Value *a, const Value *b, Value c,
                                unsigned K) = 0;
  virtual Value promoteToAccType(Value v, Type accTy) = 0;
  virtual Value emitSingleFMA(Value a, Value b, Value acc) = 0;

  virtual ~FMAVectorMultiplier() = default;
};

/// Implements a framework for FMA dot conversion to llvm.
///
/// This function implements architecture independent part of FMA dot
/// conversion and calls "multiplier" object, which is defined by caller
/// and implements architecture dependant part of conversion.
LogicalResult parametricConvertFMADot(DotOp op, DotOp::Adaptor adaptor,
                                      const LLVMTypeConverter *typeConverter,
                                      ConversionPatternRewriter &rewriter,
                                      FMAVectorMultiplier &multiplier);

/// Returns true if `op` is the chosen lowering anchor for a grouped overlap
/// set. Non-anchor grouped dots must not lower independently.
bool isGroupedDotAnchor(DotOp op);

/// Lowers a pre-selected grouped overlap set as one fused FMA schedule.
///
/// Returns failure when `op` is not grouped, is grouped but not the anchor, or
/// when the grouped shape/dependency pattern is not yet supported by the fused
/// scheduler.
LogicalResult convertGroupedFMADots(DotOp op,
                                    DotOp::Adaptor adaptor,
                                    const LLVMTypeConverter *typeConverter,
                                    ConversionPatternRewriter &rewriter);

LogicalResult convertFMADot(DotOp op, DotOp::Adaptor adaptor,
                            const LLVMTypeConverter *typeConverter,
                            ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::ascend

#endif // TRITON_CONVERSION_TRITONASCENDGPUTOLLVM_FMA_DOT_UTILITY_H
