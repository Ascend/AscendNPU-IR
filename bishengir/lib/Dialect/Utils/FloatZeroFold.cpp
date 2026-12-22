//===- FloatZeroFold.cpp - Value-exact float-zero fold helpers ------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "bishengir/Dialect/Utils/FloatZeroFold.h"

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;

TypedAttr mlir::utils::getSplatConstant(Value v) {
  if (!v)
    return {};
  Attribute attr;
  if (matchPattern(v, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
      if (dense.isSplat())
        return dense.getSplatValue<TypedAttr>();
      return {};
    }
    return dyn_cast<TypedAttr>(attr);
  }

  Type elementType = getElementTypeOrSelf(v.getType());
  if (auto fill = v.getDefiningOp<linalg::FillOp>()) {
    Value input = fill.getInputs().front();
    // A fill through a different element type can change the value of a signed
    // zero, so only peel type-preserving fills.
    if (getElementTypeOrSelf(input.getType()) == elementType)
      return getSplatConstant(input);
    return {};
  }
  if (auto cast = v.getDefiningOp<hfusion::CastOp>()) {
    Value input = cast.getInputs().front();
    // A cast through an integer type erases the sign of negative zero.
    if (getElementTypeOrSelf(input.getType()) == elementType)
      return getSplatConstant(input);
    return {};
  }
  return {};
}
