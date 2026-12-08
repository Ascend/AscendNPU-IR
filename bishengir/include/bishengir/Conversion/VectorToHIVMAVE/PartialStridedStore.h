//===- PartialStridedStore.h - Short strided stores -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_VECTORTOHIVMAVE_PARTIALSTRIDEDSTORE_H
#define BISHENGIR_CONVERSION_VECTORTOHIVMAVE_PARTIALSTRIDEDSTORE_H

#include "mlir/Support/LogicalResult.h"
#include <optional>

namespace mlir {
class PatternRewriter;
namespace vector {
class TransferWriteOp;
}
namespace hivmave::vector_lowering {
std::optional<LogicalResult>
lowerPartialStridedStore(vector::TransferWriteOp write,
                         PatternRewriter &rewriter);
} // namespace hivmave::vector_lowering
} // namespace mlir

#endif // BISHENGIR_CONVERSION_VECTORTOHIVMAVE_PARTIALSTRIDEDSTORE_H
