//===- NPUTargetSpecUtils.h - Target spec lookup ----------------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HACC_TARGETS_NPUTARGETSPECUTILS_H
#define BISHENGIR_DIALECT_HACC_TARGETS_NPUTARGETSPECUTILS_H

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpec.h.inc"

#include <optional>

namespace mlir {
namespace hacc {

/// Look up the static target spec for `target`.
std::optional<const TargetSpec *> lookupTargetSpec(TargetDevice target);

/// Resolve the target default, leaving validation to PlanMemory.
int resolveSimtVFDynamicSize(TargetDevice target, int sizeKiB, bool isExplicit);

} // namespace hacc
} // namespace mlir

#endif // BISHENGIR_DIALECT_HACC_TARGETS_NPUTARGETSPECUTILS_H
