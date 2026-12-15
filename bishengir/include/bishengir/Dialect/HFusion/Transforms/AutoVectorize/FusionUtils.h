//===- FusionUtils.h - Op classification helpers for AV2 -----------*- C++
//-*-===//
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONUTILS_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONUTILS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/IR/Builders.h"

namespace mlir {

class Operation;
class Block;

namespace hfusion {

// Create a transform::SequenceOp anchored after `func`.
transform::SequenceOp buildTransformSequenceOp(OpBuilder &builder,
                                               func::FuncOp func);

// Whether `op` resides (directly or indirectly) in `block`.
bool isOpInBlock(Operation *op, Block *block);

// Whether `op` is a LinalgOp that operates on memref operands/results.
bool isMemrefLinalgOp(Operation *op);

// Whether `op` has a rank-reducing indexing map.
bool hasRankReducingIndexingMap(Operation *op);

// Whether `op` is a non-vectorizable barrier (sync, copy, region, etc.).
bool isNonVectorizableOp(Operation *op);

// Whether `op` is eligible for fusion (LinalgOp, interleave/deinterleave).
bool isFusableOp(Operation *op);

} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONUTILS_H
