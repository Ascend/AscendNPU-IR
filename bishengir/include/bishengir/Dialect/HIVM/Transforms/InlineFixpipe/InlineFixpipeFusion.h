//===- InlineFixpipeFusion.h - Inline fixpipe fusions -----------*- C++ -*-===//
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
#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEFUSION_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEFUSION_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::hivm {

bool isUserSliceSwappable(FixpipeOp fixpipe,
                          tensor::ExtractSliceOp extractSlice);

/// Fuse a pointwise op, matrix transpose or store through compatible views.
LogicalResult inlineFixpipeConsumer(PatternRewriter &rewriter, FixpipeOp op,
                                    Operation *user, bool inlineQuantScale);
/// Returns true when the IR was rewritten.
bool swapFixpipeWithExtractSlice(PatternRewriter &rewriter, Location loc,
                                 FixpipeOp op,
                                 tensor::ExtractSliceOp extractSliceOp);
/// Hoist \p fixPipeOp out of \p scfForOp. Returns false when an operand is
/// defined inside the loop and would not dominate the hoisted position.
bool moveFixpipeOutOfScfFor(PatternRewriter &rewriter, Location loc,
                            FixpipeOp fixPipeOp, scf::ForOp scfForOp,
                            Value fixpipeResTensor);

} // namespace mlir::hivm

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEFUSION_H
