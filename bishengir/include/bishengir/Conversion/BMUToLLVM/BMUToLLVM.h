//===- BMUToLLVM.h - BMU to LLVM conversion -------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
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
