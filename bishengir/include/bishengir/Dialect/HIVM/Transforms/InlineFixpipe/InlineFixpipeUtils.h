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
                                         hivm::StoreOp storeOp);
Operation *getSingleSiftedUser(Value v);

/// `annotation.mark`, `hivm.debug`, and `tensor.dim` do not consume the value
/// they reference. `tensor.dim` reads only its shape.
bool isNonConsumingFixpipeUser(Operation *user);

/// Failure when a non-consuming user of `oldValue` cannot be pointed at
/// `newValue` without a use-before-def. `newValue` may be null when the
/// replacement has not been built: dominance is then "after `moveAfter`", the
/// point where that replacement will be inserted. Marks and debug ops move
/// after `moveAfter` (they have no results). A `tensor.dim` stays when the
/// replacement dominates it, and moves only when every user of the dimension
/// is after `moveAfter`. The same rule applies to tensor and memref
/// replacements.
LogicalResult matchNonConsumingUsersRetargetable(Value oldValue, Value newValue,
                                                 Operation *moveAfter);

/// Point non-consuming users of `oldValue` at `newValue`. `tensor.dim` becomes
/// `memref.dim` when `newValue` is a memref. When `moveAfter` is set, mark and
/// debug users are placed after it. A dim is left in place when `newValue`
/// already dominates it, and is moved after `moveAfter` only when every user
/// of the dimension is after that anchor. Returns failure, and modifies no
/// user, when a dim can neither stay nor move. The caller then skips the
/// fusion instead of erasing `oldValue` out from under that use.
LogicalResult retargetNonConsumingUsers(PatternRewriter &rewriter,
                                        Value oldValue, Value newValue,
                                        Operation *moveAfter = nullptr);
SmallVector<VCastOp> collectVCastChain(VCastOp firstCast);
std::optional<FixpipePreQuantMode> getQuantModeForCastChain(
    ArrayRef<VCastOp> castChain,
    FixpipePreQuantMode preQuant = FixpipePreQuantMode::NO_QUANT);
std::optional<FixpipePreQuantMode> getQuantMode(hivm::VCastOp castOp);
/// Structural NZ2DN transpose checks only (permutation, current NZ2ND mode,
/// unmodeled attrs). Used by fallback chain collection before cast fusion.
bool isUserTransposeStructurallyInlinable(FixpipeOp op, Operation *user);

/// Structural checks plus Native on the candidate Fixpipe
/// (dst = transpose result type, dma_mode = NZ2DN).
bool isUserTransposeInlinable(FixpipeOp op, Operation *user);

template <typename OpType>
std::optional<FixpipePreReluMode> getReluMode(OpType op) {
  if constexpr (std::is_same_v<OpType, hivm::VReluOp>)
    return hivm::symbolizeFixpipePreReluMode("NORMAL_RELU");
  llvm::report_fatal_error("unsupported ReluValue");
}

} // namespace mlir::hivm

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_INLINEFIXPIPEUTILS_H
