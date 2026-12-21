//===- I1BlockUtils.h - Shared predicate-block builders -*- C++ -*-===//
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

#ifndef BISHENGIR_HIVMAVE_TRANSFORMS_I1BLOCKUTILS_H
#define BISHENGIR_HIVMAVE_TRANSFORMS_I1BLOCKUTILS_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/IR/Builders.h"
#include <optional>

namespace mlir::hivmave::detail {
inline constexpr llvm::StringLiteral i1ProcessedAttr = "1xi1 processed";

SmallVector<int64_t> getStaticStrides(MemRefType memRefTy);
bool isSupportedByteViewSource(MemRefType memRefTy);

OpFoldResult buildStridedStorageSpan(OpBuilder &rewriter, Location loc,
                                     OpFoldResult baseOffset,
                                     ArrayRef<OpFoldResult> sizes,
                                     ArrayRef<OpFoldResult> strides);

OpFoldResult buildByteBufferBitSize(OpBuilder &rewriter, Location loc,
                                    Value byteBuffer, MemRefType byteBufferTy);

FailureOr<std::pair<SmallVector<int64_t>, int64_t>>
getStaticStridesAndOffset(MemRefType memRefTy);

FailureOr<Value>
buildRawLinearI1View(OpBuilder &rewriter, Location loc, Value rootMemref,
                     std::optional<OpFoldResult> linearBitSize = std::nullopt,
                     bool useStorageOrigin = false,
                     bool suppliedStorageSpan = false);

Value convertI1ToPreg(VectorType orgVectorTy, Value i1Val, Value offsetInVL,
                      OpBuilder &rewriter, Location loc);

bool isSingletonStoreMask(Value mask);

Value buildPredicateBlockUpdate(OpBuilder &rewriter, Location loc,
                                Value oldBlock, Value storeVal,
                                Value laneOffset, Value allMask,
                                Value storeMask = Value());

} // namespace mlir::hivmave::detail
#endif
