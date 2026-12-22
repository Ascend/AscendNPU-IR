//===- FlattenAttributes.h -----------------------------------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_FLATTENATTRIBUTES_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_FLATTENATTRIBUTES_H

#include "llvm/ADT/StringRef.h"

namespace mlir::hfusion {
inline constexpr llvm::StringLiteral kPreventFullI1CollapseAttr =
    "hfusion.prevent_full_i1_collapse";
}

#endif
