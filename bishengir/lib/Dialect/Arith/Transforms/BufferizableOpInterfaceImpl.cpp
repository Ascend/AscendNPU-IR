//===- BufferizableOpInterfaceImpl.cpp - Impl. of BufferizableOpInterface -===//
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

#include "bishengir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Utils/OpInterfaceUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::bufferization;

namespace SelectOpInterfaceExt {
/// arith.select neither reads nor writes its operands, it only forwards one of
/// them. Force the true/false OpOperands to bufferize in-place so that no
/// `bufferization.alloc_tensor` copy is inserted for them.
bool mustBufferizeInPlace(Operation *op, OpOperand &opOperand,
                          const AnalysisState &state) {
  // OpOperand 0 is the condition. OpOperands 1 and 2 are the true/false
  // operands amd only need to bufferize these two operands in-place.
  return opOperand != op->getOpOperand(0);
}
} // namespace SelectOpInterfaceExt

RegisterOpInterfaceOverride(
    /*Op=*/arith::SelectOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/mustBufferizeInPlace,
    /*Impl=*/
    &SelectOpInterfaceExt::mustBufferizeInPlace);

void bishengir::arith::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {}
