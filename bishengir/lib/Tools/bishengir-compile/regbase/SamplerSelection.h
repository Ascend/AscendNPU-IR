//===- SamplerSelection.h - Sampler matcher provenance ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TOOLS_REGBASE_SAMPLERSELECTION_H
#define BISHENGIR_TOOLS_REGBASE_SAMPLERSELECTION_H

#include "llvm/ADT/StringRef.h"
#include <memory>

namespace mlir {
class OpPassManager;
class Pass;
} // namespace mlir

namespace bishengir {
class BiShengIRCompileMainConfig;
namespace triton {
struct LowerTritonPipelineOptions;
}
namespace regbase {
void setupLowerTritonPipelineOptions(
    triton::LowerTritonPipelineOptions &options,
    const BiShengIRCompileMainConfig &config);
void buildRequestLayoutInputPipeline(mlir::OpPassManager &pm,
                                     const BiShengIRCompileMainConfig &config);
std::unique_ptr<mlir::Pass>
createRequestWarpLayoutPass(const BiShengIRCompileMainConfig &config);
} // namespace regbase
} // namespace bishengir

namespace bishengir::sampler {
std::unique_ptr<mlir::Pass> createSparseTokenPass();
std::unique_ptr<mlir::Pass> createDeferredCoarseCrossingPass();

inline constexpr llvm::StringLiteral kFineSelection =
    "bishengir.sampler_fine_selection";
inline constexpr llvm::StringLiteral kCoarseSelection =
    "bishengir.sampler_coarse_selection";
} // namespace bishengir::sampler

#endif
