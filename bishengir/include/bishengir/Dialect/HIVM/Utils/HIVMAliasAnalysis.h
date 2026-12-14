//===- HIVMAliasAnalysis.h - Memory region alias queries -------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_UTILS_HIVMALIASANALYSIS_H
#define BISHENGIR_DIALECT_HIVM_UTILS_HIVMALIASANALYSIS_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <tuple>

namespace mlir::utils {

// Equal layouts have corresponding axes even when the views start at
// different addresses. Keep the source in the key to distinguish buffers.
using GMViewLayout = std::tuple<OpFoldResult, SmallVector<OpFoldResult, 4>,
                                SmallVector<OpFoldResult, 4>>;
GMViewLayout getGMViewLayout(memref::ReinterpretCastOp view);

/// Compare memref ranges using their MLIR address and view operations.
/// Returns NoAlias when proven disjoint, otherwise MayAlias. No IR is changed.
/// Assumes signed address arithmetic, including intermediates, never overflows.
class HIVMAliasAnalysis {
public:
  explicit HIVMAliasAnalysis(Operation *op) : aliasAnalysis(op), scope(op) {}

  /// Use only assumptions dominating context; omit it to ignore assumptions.
  AliasResult alias(Value lhs, Value rhs, Operation *context = nullptr);

private:
  mlir::AliasAnalysis aliasAnalysis;
  Operation *scope;
};

} // namespace mlir::utils

#endif // BISHENGIR_DIALECT_HIVM_UTILS_HIVMALIASANALYSIS_H
