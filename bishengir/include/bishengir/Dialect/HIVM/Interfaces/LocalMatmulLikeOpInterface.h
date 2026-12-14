//===- LocalMatmulLikeOpInterface.h ---------------------------------------===//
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

#ifndef BISHENGIR_DIALECT_HIVM_INTERFACES_LOCALMATMULLIKEOPINTERFACE_H
#define BISHENGIR_DIALECT_HIVM_INTERFACES_LOCALMATMULLIKEOPINTERFACE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir {
namespace hivm {
class DataLayoutAttr;
enum class MatmulBiasMode : uint32_t;

namespace detail {

FailureOr<DataLayoutAttr> getLocalMatmulOperandALayoutImpl(Operation *op);
FailureOr<DataLayoutAttr> getLocalMatmulOperandBLayoutImpl(Operation *op);
FailureOr<DataLayoutAttr> getLocalMatmulOperandCLayoutImpl(Operation *op);
llvm::SmallDenseMap<Value, DataLayoutAttr>
getLocalMatmulOperandsCurrentLayoutImpl(Operation *op);
llvm::SmallDenseMap<Value, DataLayoutAttr>
getLocalMatmulOperandsTargetLayoutImpl(Operation *op);
Value getLocalMatmulPingPongSignalLibValueImpl(Operation *op,
                                               OpBuilder &builder);

} // namespace detail
} // namespace hivm
} // namespace mlir

// Include the generated interface declarations.
#include "bishengir/Dialect/HIVM/Interfaces/LocalMatmulLikeOpInterface.h.inc"

#endif // BISHENGIR_DIALECT_HIVM_INTERFACES_LOCALMATMULLIKEOPINTERFACE_H
