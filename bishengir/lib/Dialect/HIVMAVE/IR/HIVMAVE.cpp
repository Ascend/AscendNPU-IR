//===- AVE.cpp - AVE ops implementation -----------------------------------===//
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

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/InliningUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/TypeSwitch.h"

#include <numeric>

using namespace mlir;
using namespace mlir::hivmave;

#include "bishengir/Dialect/HIVMAVE/IR/AVEEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
// Suppress warnings when these static functions unused.
LLVM_ATTRIBUTE_UNUSED static OptionalParseResult
generatedTypeParser(AsmParser &parser, StringRef *mnemonic, Type &value);
LLVM_ATTRIBUTE_UNUSED static LogicalResult
generatedTypePrinter(Type def, AsmPrinter &printer);
#include "bishengir/Dialect/HIVMAVE/IR/AVETypes.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "bishengir/Dialect/HIVMAVE/IR/AVEAttrs.cpp.inc"

#include "bishengir/Dialect/HIVMAVE/IR/AVEDialect.cpp.inc"

namespace {

struct AVEInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  // A helper may inherit the caller's SIMD scope or carry its own scope.
  // Checking only the current nesting would reject valid helper calls.
  bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final {
    return true;
  }

  bool isLegalToInline(Region *, Region *, bool, IRMapping &) const final {
    return true;
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// AVEDialect
//===----------------------------------------------------------------------===//

void hivmave::AVEDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "bishengir/Dialect/HIVMAVE/IR/AVEOps.cpp.inc"
      >();
  // uncomment when adding types
  addTypes<
#define GET_TYPEDEF_LIST
#include "bishengir/Dialect/HIVMAVE/IR/AVETypes.cpp.inc"
      >();

  addAttributes<
#define GET_ATTRDEF_LIST
#include "bishengir/Dialect/HIVMAVE/IR/AVEAttrs.cpp.inc"
      >();

  addInterfaces<AVEInlinerInterface>();
}
