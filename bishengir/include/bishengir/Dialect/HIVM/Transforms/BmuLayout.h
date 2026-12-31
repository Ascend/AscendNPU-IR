//===- BmuLayout.h - BMU byte layout and window bounds ------------------===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMULAYOUT_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMULAYOUT_H

#include "bishengir/Dialect/BMU/IR/BMU.h"
#include "mlir/IR/BuiltinOps.h"
#include <optional>

namespace mlir::hivm::detail {

/// Read the target alignment in bytes when the device specifies it.
std::optional<int64_t> getBmuMemberAlignmentBytes(ModuleOp module,
                                                  ::Buffer buffer);

/// Static offsets are relative to an aligned window base. Use the A6 UB
/// alignment when the device spec omits it.
int64_t getBmuWindowAlignmentBytes(ModuleOp module, ::Buffer buffer);

/// The hardware segment may begin at an unaligned byte address.
int64_t getBmuAlignedWindowBase(int64_t startSlice, int64_t sliceBytes,
                                int64_t alignmentBytes);

/// Leading alignment padding and the compiler-reserved slice are unavailable.
int64_t getBmuUsableWindowBytes(::Buffer buffer, int64_t startSlice,
                                int64_t endSlice, int64_t sliceBytes,
                                int64_t alignmentBytes);

/// Check a half-open range without overflowing when adding the span.
bool fitsBmuByteRange(int64_t offset, int64_t span, int64_t capacity);

/// Return the extent from the supplied base through the last addressed byte.
/// Resolve constant dynamic dimensions and account for static layout strides,
/// holes and offsets. Unknown or negative layout components cannot be bounded.
std::optional<int64_t> getBmuViewBytes(MemRefType type,
                                       ValueRange dynamicSizes = {});

} // namespace mlir::hivm::detail

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMULAYOUT_H
