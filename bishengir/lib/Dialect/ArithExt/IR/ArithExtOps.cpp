//===- ArithExtOps.cpp - Implementation of Arith Ext dialect operations ---===//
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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/CommonFolders.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include <optional>

#define GET_OP_CLASSES
#include "bishengir/Dialect/ArithExt/IR/ArithExtOps.cpp.inc"

using namespace mlir;

//===----------------------------------------------------------------------===//
// DivFHPOp folder
//===----------------------------------------------------------------------===//
OpFoldResult arithExt::DivFHPOp::fold(FoldAdaptor adaptor) {
  return constFoldBinaryOpConditional<FloatAttr>(
      adaptor.getOperands(),
      /*calculate=*/
      [](const APFloat &a, const APFloat &b) -> std::optional<APFloat> {
        APFloat out = a; // IMPORTANT: make a mutable copy
        out.divide(b, APFloat::rmNearestTiesToEven); // divide mutates 'out'
        return out;
      });
}

/// Materialize an integer or floating point constant.
Operation *arithExt::ArithExtDialect::materializeConstant(OpBuilder &builder,
                                                          Attribute value,
                                                          Type type,
                                                          Location loc) {
  if (auto poison = dyn_cast<ub::PoisonAttr>(value))
    return builder.create<ub::PoisonOp>(loc, type, poison);

  return arith::ConstantOp::materialize(builder, value, type, loc);
}
