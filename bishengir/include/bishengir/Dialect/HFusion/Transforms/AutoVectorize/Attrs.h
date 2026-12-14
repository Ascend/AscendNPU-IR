//===- Attrs.h - Auto vectorization transform attributes --------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_ATTRS_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_ATTRS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"

#include <string>

namespace mlir {
namespace hfusion {
namespace auto_vectorize {

inline constexpr llvm::StringLiteral kPayloadRootTagPrefix =
    "auto_vectorize_v2.payload.";
inline constexpr llvm::StringLiteral kTransformRootTagPrefix =
    "auto_vectorize_v2.transform.";

inline std::string getPayloadRootTag(llvm::StringRef funcName) {
  return (llvm::Twine(kPayloadRootTagPrefix) + funcName).str();
}

inline std::string getTransformRootTag(llvm::StringRef funcName) {
  return (llvm::Twine(kTransformRootTagPrefix) + funcName).str();
}

} // namespace auto_vectorize
} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_ATTRS_H
