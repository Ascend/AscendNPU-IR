//===- ShapeRegistry.h - Loop-shape registry for CV heuristics --*- C++ -*-===//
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
#ifndef BISHENGIR_DIALECT_HIVM_UTILS_SHAPEREGISTRY_H
#define BISHENGIR_DIALECT_HIVM_UTILS_SHAPEREGISTRY_H

#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir {
namespace hivm {

/// True when `name` or any substring fingerprints to a registered loop shape.
/// Decorated symbols such as `_mix_aic` / `_mix_aiv` suffixes still match.
/// An empty registry never matches.
bool isLoopShapeRegistered(llvm::StringRef name);

/// True when `name` or any substring fingerprints to the temporary
/// bind-sub-block skip-list (currently paged-decode kernels). Matching
/// kernels stay on CV1:1 (`limit_sub_block_id0`) instead of CV1:2 mix AIV.
/// This list is independent of `isLoopShapeRegistered` so skip names do not
/// enable preload / TCB heuristics.
bool shouldSkipBindSubBlock(llvm::StringRef name);

/// True when `name` matches a kernel that stays on the legacy CV pipeline.
/// PipelineV2 preload is not run for these kernels, including when
/// `--use-pipelinev2` is set. Decorated symbols still match.
bool shouldKeepLegacyCVPipeline(llvm::StringRef name);

/// Select PipelineV2 directly for preload. Match the full kernel name,
/// ignoring a single optional leading underscore.
bool shouldUseDirectV2Preload(llvm::StringRef name);

/// Allow-list for DedupInsertedL1StagingPattern. It is
/// `isLoopShapeRegistered` excluding kernels that regress when two private
/// L1 stagings of the same tensor are merged. The exclusion is currently
/// `chunk_kda_bwd_kernel_intra` and
/// `chunk_kda_fwd_kernel_intra_safe_gate_fused`.
bool shouldDedupInsertedL1Staging(llvm::StringRef name);

/// Shared gate for registered-kernel CV / preload heuristics.
/// LIT may pass `--bypass-shape-registry` to force the heuristic on.
/// Otherwise `--enable-preload`, a non-zero `--set-workspace-multibuffer`,
/// and a registered kernel name are all required.
/// Covers LCD backup extraction (intra-WI and cross-WI), dest-sink / delay /
/// merge-same-preload heuristics, the 3530 same-stage cross-WI carry
/// exception (collect LCD ops on the standard path; pin both ends to
/// preload 0 when an independent stage remains). Otherwise registered skew
/// loops can retain all scopes at stage zero without overlapping iterations.
/// Also covers the 3160 sign-extended while-bound normalize, byte-vs-byte
/// buffer-size compare, dynamic-TCB view rematerialization, and pre-CVP
/// buffer-size prep.
/// Also covers the post-CVP independent-preload hoist and shared-A matmul
/// clustering. Duplicate inserted L1 copies use
/// `shouldDedupInsertedL1Staging`, which is this registry minus
/// `chunk_kda_bwd_kernel_intra` and
/// `chunk_kda_fwd_kernel_intra_safe_gate_fused`.
/// Also covers the early-CBUF nested vf-scope. Off-registry kernels keep
/// that copy in the outer preload scope.
inline bool allowLoopShapeHeuristics(bool bypassShapeRegistry,
                                     llvm::StringRef funcName,
                                     bool enablePreload,
                                     int64_t workspaceMultiBuffer) {
  return bypassShapeRegistry || (enablePreload && workspaceMultiBuffer != 0 &&
                                 isLoopShapeRegistered(funcName));
}

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_UTILS_SHAPEREGISTRY_H
