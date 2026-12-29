//===- InlineFixpipeUtils.h - Shared InlineFixpipe queries ---------------===//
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
#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEUTILS_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEUTILS_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>
#include <type_traits>

namespace mlir::hivm {

inline constexpr llvm::StringLiteral kFallbackNotExec = "fallback_not_exec";

bool isInsideVectorScope(Operation *op);
LogicalResult matchFixpipeStoreInlinable(PatternRewriter &rewriter,
                                         hivm::FixpipeOp fixpipeOp,
                                         hivm::StoreOp storeOp,
                                         MemRefType matrixDst = {});

/// The root matcher allows one op to read the result as both input and init.
/// Fallback replay requires one consuming use.
Operation *getSingleSiftedUser(Value v, bool allowRepeatedUses = false);

SmallVector<VCastOp> collectVCastChain(VCastOp firstCast);
std::optional<FixpipePreQuantMode> getQuantModeForCastChain(
    ArrayRef<VCastOp> castChain,
    FixpipePreQuantMode preQuant = FixpipePreQuantMode::NO_QUANT);
std::optional<FixpipePreQuantMode> getQuantMode(hivm::VCastOp castOp);
/// Structural NZ2DN transpose checks only (permutation, current NZ2ND mode,
/// unmodeled attrs). Used by fallback chain collection before cast fusion.
bool isUserTransposeStructurallyInlinable(FixpipeOp op, Operation *user);

template <typename OpType>
std::optional<FixpipePreReluMode> getReluMode(OpType op) {
  if constexpr (std::is_same_v<OpType, hivm::VReluOp>)
    return hivm::symbolizeFixpipePreReluMode("NORMAL_RELU");
  llvm::report_fatal_error("unsupported ReluValue");
}

} // namespace mlir::hivm

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEUTILS_H
