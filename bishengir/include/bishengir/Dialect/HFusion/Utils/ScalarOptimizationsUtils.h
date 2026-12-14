//===- ScalarOptimizationsUtils.h - Scalar optimization utilities ---------===//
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

#ifndef BISHENGIR_DIALECT_HFUSION_UTILS_SCALAROPTIMIZATIONSUTILS_H
#define BISHENGIR_DIALECT_HFUSION_UTILS_SCALAROPTIMIZATIONSUTILS_H

#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir {
namespace hfusion {
namespace detail {

bool isSingletonTensorType(Type type);
bool isZeroRankTensorType(Type type);

bool isVectorToScalarTransfer(tensor::ExtractOp extractOp);
bool isVectorToScalarTransfer(Operation *op);

bool isScalarInsert(tensor::InsertOp insertOp);
bool isScalarInsert(Operation *op);

bool isStaticRankOneFill(Operation *op);
bool isScalarToVectorTransfer(Operation *op);

} // namespace detail
} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_UTILS_SCALAROPTIMIZATIONSUTILS_H
