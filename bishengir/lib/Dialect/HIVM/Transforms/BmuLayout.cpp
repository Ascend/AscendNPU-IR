//===- BmuLayout.cpp - BMU byte layout and window bounds ----------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/BmuLayout.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

namespace mlir::hivm::detail {

/// Read the target alignment in bytes when the device specifies it.
std::optional<int64_t> getBmuMemberAlignmentBytes(ModuleOp module,
                                                  ::Buffer buffer) {
  if (!module)
    return std::nullopt;
  auto spec = hacc::utils::getNPUTargetSpec(module);
  if (!spec)
    return std::nullopt;

  auto getAlignmentEntry = [buffer]() -> std::optional<hacc::DeviceSpec> {
    switch (buffer) {
    case ::Buffer::UB:
      return hacc::DeviceSpec::UB_ALIGN_SIZE;
    case ::Buffer::L1:
      return hacc::DeviceSpec::L1_ALIGN_SIZE;
    case ::Buffer::L0C:
      return hacc::DeviceSpec::L0C_ALIGN_SIZE;
    default:
      return std::nullopt;
    }
  };
  auto key = getAlignmentEntry();
  if (!key)
    return std::nullopt;
  auto entry = spec->getSpecForIdentifierEnum(*key);
  if (!entry)
    return std::nullopt;
  auto attr = dyn_cast<IntegerAttr>(entry.getValue());
  if (!attr || attr.getInt() <= 0 || attr.getInt() % 8 != 0)
    return std::nullopt;
  return attr.getInt() / 8;
}

/// Static offsets are relative to an aligned window base. Use the A6 UB
/// alignment when the device spec omits it.
int64_t getBmuWindowAlignmentBytes(ModuleOp module, ::Buffer buffer) {
  return getBmuMemberAlignmentBytes(module, buffer)
      .value_or(buffer == ::Buffer::UB ? 32 : 1);
}

/// The hardware segment may begin at an unaligned byte address.
int64_t getBmuAlignedWindowBase(int64_t startSlice, int64_t sliceBytes,
                                int64_t alignmentBytes) {
  return llvm::alignTo(startSlice * sliceBytes, alignmentBytes);
}

/// The top UB slice is outside the static arena even when the register's
/// fourth segment extends to the end of the physical ring.
static int64_t getBmuStaticWindowEnd(::Buffer buffer, int64_t endSlice,
                                     int64_t sliceBytes) {
  constexpr int64_t kAscend960StaticUbBytes = 376 * 1024;
  int64_t end = endSlice * sliceBytes;
  return buffer == ::Buffer::UB ? std::min(end, kAscend960StaticUbBytes) : end;
}

/// Leading alignment padding and the compiler-reserved slice are unavailable.
int64_t getBmuUsableWindowBytes(::Buffer buffer, int64_t startSlice,
                                int64_t endSlice, int64_t sliceBytes,
                                int64_t alignmentBytes) {
  return getBmuStaticWindowEnd(buffer, endSlice, sliceBytes) -
         getBmuAlignedWindowBase(startSlice, sliceBytes, alignmentBytes);
}

/// Check a half-open range without overflowing when adding the span.
bool fitsBmuByteRange(int64_t offset, int64_t span, int64_t capacity) {
  return offset >= 0 && span >= 0 && offset <= capacity &&
         span <= capacity - offset;
}

/// Return the extent from the supplied base through the last addressed byte.
/// Resolve constant dynamic dimensions and account for static layout strides,
/// holes and offsets. Unknown or negative layout components cannot be bounded.
std::optional<int64_t> getBmuViewBytes(MemRefType type,
                                       ValueRange dynamicSizes) {
  Type element = type.getElementType();
  if (!element.isIntOrFloat() || element.getIntOrFloatBitWidth() % 8 != 0)
    return std::nullopt;
  int64_t elementBytes = element.getIntOrFloatBitWidth() / 8;
  SmallVector<int64_t> shape(type.getShape());
  auto dynamic = dynamicSizes.begin();
  for (int64_t &dim : shape) {
    if (!ShapedType::isDynamic(dim))
      continue;
    APInt constant;
    if (dynamic == dynamicSizes.end() ||
        !matchPattern(*dynamic++, m_ConstantInt(&constant)) ||
        !constant.isSignedIntN(64) || constant.isNegative())
      return std::nullopt;
    dim = constant.getSExtValue();
  }
  if (llvm::is_contained(shape, 0))
    return 0;

  int64_t extent = 1;
  if (type.getLayout().isIdentity()) {
    for (int64_t dim : shape)
      if (llvm::MulOverflow(extent, dim, extent))
        return std::nullopt;
  } else {
    SmallVector<int64_t> strides;
    int64_t offset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(type, strides, offset)) || offset < 0)
#else
    if (failed(type.getStridesAndOffset(strides, offset)) || offset < 0)
#endif
      return std::nullopt;
    if (llvm::AddOverflow(extent, offset, extent))
      return std::nullopt;
    for (auto [dim, stride] : llvm::zip(shape, strides)) {
      int64_t contribution;
      if (stride < 0 || llvm::MulOverflow(dim - 1, stride, contribution) ||
          llvm::AddOverflow(extent, contribution, extent))
        return std::nullopt;
    }
  }

  int64_t bytes;
  if (llvm::MulOverflow(extent, elementBytes, bytes))
    return std::nullopt;
  return bytes;
}

} // namespace mlir::hivm::detail
