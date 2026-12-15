//===- Utils.h - Scope Dialect Utilities ------------------------*- C++ -*-===//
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

#ifndef BISHENGIR_SCOPE_DIALECT_UTILS_H
#define BISHENGIR_SCOPE_DIALECT_UTILS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"

namespace mlir {
namespace scope {
namespace utils {

// check if funcOp is manual vf scope
bool isManualVFScope(func::FuncOp funcOp);

// Check if operations is in cube scope
bool isInCubeScope(Operation *op);

} // namespace utils
} // namespace scope
} // namespace mlir

#endif // BISHENGIR_SCOPE_DIALECT_UTILS_H
