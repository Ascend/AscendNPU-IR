//===- ArithExtDialect.cpp - MLIR dialect for Arith Ext implementation ----===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/ArithExt/IR/ArithExt.h"
#include "bishengir/Dialect/ArithExt/IR/ArithExtOpsDialect.cpp.inc"
#include "mlir/Transforms/InliningUtils.h"

namespace {
/// This class defines the interface for handling inlining with arith ext
/// operations.
struct ArithExtInlinerInterface : public mlir::DialectInlinerInterface {
  using mlir::DialectInlinerInterface::DialectInlinerInterface;

  /// All operations within arith ext ops can be inlined.
  bool isLegalToInline(mlir::Operation *, mlir::Region *, bool,
                       mlir::IRMapping &) const final {
    return true;
  }
};
} // namespace

void mlir::arithExt::ArithExtDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "bishengir/Dialect/ArithExt/IR/ArithExtOps.cpp.inc"
      >();
  addInterfaces<ArithExtInlinerInterface>();
}
