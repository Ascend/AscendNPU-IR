//===- FloatZeroFold.h - Value-exact sub-zero fold helpers ----*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_UTILS_FLOATZEROFOLD_H
#define BISHENGIR_DIALECT_UTILS_FLOATZEROFOLD_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::utils {

/// Return the typed scalar constant behind \p v, peeling `linalg.fill` and
/// `hfusion.cast` producers whose element type matches \p v . A splat constant
/// returns its splat element attribute. Returns null if \p v is not a splat
/// constant. The peel stops when the element type changes: a cast through an
/// integer type loses the sign of negative zero, and an integer zero promoted
/// to floating point becomes positive zero.
TypedAttr getSplatConstant(Value v);

/// Returns true iff replacing `x - c` with `x` is exact for every `x`,
/// including signed zeros.
///
///   Floating point: only positive zero is a subtractive identity; negative
///   zero is not, since `(-0.0) - (-0.0)` is `+0.0`.
///   Integer: zero is an identity.
///
/// The predicate is target-agnostic; callers decide which targets adopt it
/// (currently Ascend950 only) so that other targets keep their existing IR.
inline bool isSubIdentityZero(TypedAttr attr) {
  if (!attr)
    return false;
  if (auto f = dyn_cast<FloatAttr>(attr))
    return f.getValue().isZero() && !f.getValue().isNegative();
  if (auto i = dyn_cast<IntegerAttr>(attr))
    return i.getValue().isZero();
  return false;
}

/// Same as above for a value. Also requires the element types to line up,
/// since replacing an operation with the surviving operand is only legal when
/// its type is unchanged. An integer zero promoted into a floating-point
/// subtraction becomes positive floating zero.
inline bool isSubIdentityZeroOperand(Value constant, Type resultType) {
  TypedAttr attr = getSplatConstant(constant);
  if (!isSubIdentityZero(attr))
    return false;
  if (isa<IntegerAttr>(attr))
    return isa<IntegerType>(getElementTypeOrSelf(resultType));
  return true;
}

/// Moving a negate is exact only if all operands and results stay in the same
/// modular integer domain, including the destination of a structured op.
inline bool hasIntegerDomain(Operation *op, Type elementType) {
  auto sameElementType = [elementType](Type type) {
    return getElementTypeOrSelf(type) == elementType;
  };
  return isa<IntegerType>(elementType) &&
         llvm::all_of(op->getOperandTypes(), sameElementType) &&
         llvm::all_of(op->getResultTypes(), sameElementType);
}

} // namespace mlir::utils

#endif // BISHENGIR_DIALECT_UTILS_FLOATZEROFOLD_H
