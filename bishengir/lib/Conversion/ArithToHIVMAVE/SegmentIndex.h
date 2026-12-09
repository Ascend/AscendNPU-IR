//===- SegmentIndex.h - Segmented lane indices ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_ARITHTOHIVMAVE_SEGMENTINDEX_H
#define BISHENGIR_CONVERSION_ARITHTOHIVMAVE_SEGMENTINDEX_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::hivmave::vector_lowering {
/// Divide the unsigned VCI lane index by a power-of-two segment length.
/// The target has native scalar right shifts for the i16 and i32 index types.
inline Value shiftSegmentIndex(OpBuilder &builder, Location loc, Value index,
                               int64_t segmentLength, Value mask) {
  auto type = cast<VectorType>(index.getType());
  unsigned width = type.getElementTypeBitWidth();
  if ((width != 16 && width != 32) || !llvm::isPowerOf2_64(segmentLength))
    return {};
  Value shift = builder.create<arith::ConstantIntOp>(
      loc, llvm::Log2_64(segmentLength), width);
  Value isSigned = builder.create<arith::ConstantIntOp>(loc, false, 1);
  return builder.create<VFShrsOp>(loc, type, index, shift, mask, isSigned);
}
} // namespace mlir::hivmave::vector_lowering

#endif // BISHENGIR_CONVERSION_ARITHTOHIVMAVE_SEGMENTINDEX_H
