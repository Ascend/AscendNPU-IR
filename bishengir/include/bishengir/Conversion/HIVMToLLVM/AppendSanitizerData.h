//===- AppendSanitizerData.cpp - Append and use args ----------------------===//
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
// This file implements a pass to append allocated space for sanitizer.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_CONVERSION_HIVMTOLLVM_APPENDSANITIZERDATA_H
#define BISHENGIR_CONVERSION_HIVMTOLLVM_APPENDSANITIZERDATA_H

#include "llvm/ADT/StringRef.h"
#include <memory>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class Pass;

#define GEN_PASS_DECL_APPENDSANITIZERDATA
#include "bishengir/Conversion/Passes.h.inc"

std::unique_ptr<Pass> createAppendSanitizerDataPass();
} // namespace mlir

#endif // ISHENGIR_CONVERSION_HIVMTOLLVM_APPENDSANITIZERDATA_H
