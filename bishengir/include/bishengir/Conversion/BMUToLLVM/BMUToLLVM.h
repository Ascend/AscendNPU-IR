//===- BMUToLLVM.h - BMU to LLVM conversion -------------------*- C++ -*-===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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

#ifndef BISHENGIR_CONVERSION_BMUTOLLVM_BMUTOLLVM_H
#define BISHENGIR_CONVERSION_BMUTOLLVM_BMUTOLLVM_H

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

// ODS-generated pass declarations.
#include "bishengir/Conversion/Passes.h.inc"

namespace mlir {

/// Create a BMU to LLVM conversion pass.
std::unique_ptr<Pass> createConvertBMUToLLVMPass();

/// Populate BMU to LLVM conversion patterns.
void populateBMUToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns);

/// Configure the conversion target for BMU legalization.
/// Marks BMU semantic ops as illegal and BMU intrinsic wrappers as legal.
void configureBMULegalizeForExportTarget(ConversionTarget &target);

} // namespace mlir

#endif // BISHENGIR_CONVERSION_BMUTOLLVM_BMUTOLLVM_H
