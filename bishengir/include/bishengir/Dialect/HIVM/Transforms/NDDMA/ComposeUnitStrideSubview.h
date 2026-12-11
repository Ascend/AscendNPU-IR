//===- ComposeUnitStrideSubview.h - Fuse unit-stride subviews ---*- C++ -*-===//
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
// Patterns for folding chains of unit-stride subviews, including dynamic sizes.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_NDDMA_COMPOSEUNITSTRIDESUBVIEW_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_NDDMA_COMPOSEUNITSTRIDESUBVIEW_H

namespace mlir {
class MLIRContext;
class RewritePatternSet;

namespace hivm {
namespace nddma {

void populateComposeUnitStrideSubviewPatterns(RewritePatternSet &patterns,
                                              MLIRContext *context);

} // namespace nddma
} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_NDDMA_COMPOSEUNITSTRIDESUBVIEW_H
