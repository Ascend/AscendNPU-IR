//===- HFusionToHIVM.h - HFusion to HIVM Conversion Patterns ----*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
//
// Provides patterns to convert HFusion dialect to HIVM dialect.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_HFUSIONTOHIVM_HFUSIONTOHIVM_H
#define BISHENGIR_CONVERSION_HFUSIONTOHIVM_HFUSIONTOHIVM_H

#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVMPass.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"

#include <memory>

namespace mlir {
class RewritePatternSet;

// Legacy annotation mark for packed s4-in-i8 matmul inputs; kept until packed
// input formats are unified under a generalized matmul data-format attribute.
inline constexpr llvm::StringLiteral kEnableI4AttrName = "enable_i4";

/// Resolved pass options and execution model for HFusion-to-HIVM lowering.
struct HFusionToHIVMLoweringConfig {
  ConvertHFusionToHIVMOptions passOptions;
  bool isRegBased = false;
};

/// Base class for HFusion-to-HIVM patterns that depend on lowering config.
template <typename OpTy>
class HFusionToHIVMPattern : public OpRewritePattern<OpTy> {
public:
  HFusionToHIVMPattern(MLIRContext *context,
                       const HFusionToHIVMLoweringConfig &config,
                       PatternBenefit benefit = 1)
      : OpRewritePattern<OpTy>(context, benefit), config(config) {}

protected:
  const HFusionToHIVMLoweringConfig config;
};

void populateReductionPatternsAndLegality(
    RewritePatternSet &patterns, ConversionTarget &target,
    const HFusionToHIVMLoweringConfig &config);

void populateMatmulPatternsAndLegality(
    RewritePatternSet &patterns, ConversionTarget &target,
    const HFusionToHIVMLoweringConfig &config);

} // namespace mlir

#endif // BISHENGIR_CONVERSION_HFUSIONTOHIVM_HFUSIONTOHIVM_H
