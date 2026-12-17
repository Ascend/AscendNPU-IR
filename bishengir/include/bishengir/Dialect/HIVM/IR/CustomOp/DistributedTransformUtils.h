//===- DistributedTransformUtils.h - Utilities for Distributed HIVM Ops ---===//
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

#ifndef BISHENGIR_DIALECT_HIVM_IR_CUSTOMOP_DISTRIBUTED_TRANSFORM_UTILS_H
#define BISHENGIR_DIALECT_HIVM_IR_CUSTOMOP_DISTRIBUTED_TRANSFORM_UTILS_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "llvm/ADT/StringSet.h"

#include <string>

namespace mlir {
namespace hivm {

/// Known distributed shmem interpreter custom op names.
extern const llvm::StringSet<> shmemCoreTypeInferFromPreOp;

/// Symbol names for distributed shmem layout inference.
extern const std::string kShmemPtr;
extern const std::string kShmemConsumeToken;

/// Returns true when `op` is a distributed-marked `hivm.hir.custom` or
/// `hivm.hir.custom_macro`.
inline bool isDistributedTypeCustomOp(Operation *op) {
  return op->hasAttr(hivm::IsDistributedAttr::name) &&
         (llvm::isa<hivm::CustomOp>(op) || llvm::isa<hivm::CustomMacroOp>(op));
}

// Preload cannot model dependencies through a remote peer. Hoisting a
// blocking wait ahead of the notification that lets the peer respond can
// deadlock. Hoisting a load across a barrier can read stale data.
inline bool containsBlockingShmemOp(Operation *loop) {
  return loop
      ->walk([](CustomOp op) {
        if (!isDistributedTypeCustomOp(op))
          return WalkResult::advance();
        auto symbol = op.getSymbol();
        // Covers dl.wait and the typed wait_until wrappers.
        if (StringRef(symbol).starts_with("aclshmem_wait_") ||
            symbol == "aclshmem_signal_wait_until")
          return WalkResult::interrupt();
        return symbol == "aclshmem_barrier" ||
                       symbol == "aclshmem_barrier_all" ||
                       symbol == "aclshmem_barrier_mix_1_2" ||
                       symbol == "aclshmem_barrier_all_mix_1_2" ||
                       symbol == "aclshmemx_barrier_vec" ||
                       symbol == "aclshmemx_barrier_all_vec"
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

/// Returns true when `op` is a shmem notify custom op.
inline bool isShmemNotifyCustomOp(CustomOp op) {
  return shmemCoreTypeInferFromPreOp.contains(op.getSymbol());
}

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_IR_CUSTOMOP_DISTRIBUTED_TRANSFORM_UTILS_H
