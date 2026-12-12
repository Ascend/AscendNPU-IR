//===- VFFusionOutliner.h -------------------------------------------------===//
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

#ifndef BISHENGIR_DIALECT_ANALYSIS_VFFUSION_OUTLINER_H
#define BISHENGIR_DIALECT_ANALYSIS_VFFUSION_OUTLINER_H

#include "bishengir/Dialect/Analysis/VFFusion/VFFusionBlock.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/Support/Debug.h"

namespace mlir {
namespace analysis {

class VFFusionOutliner {
protected:
  IRMapping mapFromCloning;

public:
  virtual FailureOr<func::FuncOp>
  outline(func::FuncOp funcOp, VFFusionBlock &fusedBlock, OpBuilder &builder);
  virtual FailureOr<func::CallOp> createInvoke(func::FuncOp fusedFunction,
                                               VFFusionBlock &fusedBlock,
                                               OpBuilder &builder);
  VFFusionOutliner() = default;
  virtual ~VFFusionOutliner() = default;
};

} // namespace analysis
} // namespace mlir
#endif
