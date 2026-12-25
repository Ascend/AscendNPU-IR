//===- NPUTargetSpec.cpp - Target spec table -----------------------------===//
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
//
// Owns the generated target spec table. This translation unit is the single
// place that includes NPUTargetSpec.cpp.inc, so the non-inline symbols it
// defines are emitted exactly once.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"

#include "bishengir/Dialect/HACC/Targets/NPUTargetSpec.cpp.inc"

namespace mlir {
namespace hacc {

std::optional<const TargetSpec *> lookupTargetSpec(TargetDevice target) {
  return getTargetSpec(target);
}

int resolveSimtVFDynamicSize(TargetDevice target, int sizeKiB,
                             bool isExplicit) {
  if (isExplicit)
    return sizeKiB;

  auto spec = lookupTargetSpec(target);
  if (!spec || !(*spec)->DefaultSimtVFDynamicSize)
    return sizeKiB;

  return (*spec)->DefaultSimtVFDynamicSize;
}

} // namespace hacc
} // namespace mlir
