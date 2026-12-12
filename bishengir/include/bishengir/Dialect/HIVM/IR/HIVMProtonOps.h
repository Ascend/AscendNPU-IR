//===- HIVMProtonOps.h ------------------------------------------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_IR_HIVMPROTONOPS_H
#define BISHENGIR_DIALECT_HIVM_IR_HIVMPROTONOPS_H

#include <cstdint>

namespace mlir::hivm::proton {

// 12-bit DFX region_id layout:
//   bits [9:0]  - logical scope / region id
//   bit  10     - always 1, MindStudio parser requirement
//   bit  11     - 0 = start, 1 = end
inline constexpr uint32_t kRegionIdBits = 12;
inline constexpr uint32_t kMaxRegionId = (1U << kRegionIdBits) - 1;
inline constexpr uint32_t kLogicalScopeIdBits = 10;
inline constexpr uint32_t kMaxScopeCount = 1U << kLogicalScopeIdBits;
inline constexpr uint32_t kRequiredRegionIdMask = 1U << 10;
inline constexpr uint32_t kStartEndBit = 11;
inline constexpr uint32_t kStartEndMask = 1U << kStartEndBit;

// Experimental collector protocol; reserved markers are not user scopes.
inline constexpr uint32_t kInstrumentationFormatVersion = 2;
inline constexpr uint32_t kMaxInstrumentedScopeCount = 0x188;
inline constexpr uint32_t kOuterScopeDrain = 0xfff;
inline constexpr uint32_t kKernelExitDrain = 0x10000;

constexpr uint32_t getStartRegionId(uint32_t logicalScopeId) {
  return logicalScopeId | kRequiredRegionIdMask;
}

constexpr uint32_t getEndRegionId(uint32_t logicalScopeId) {
  return logicalScopeId | kRequiredRegionIdMask | kStartEndMask;
}

} // namespace mlir::hivm::proton

#endif // BISHENGIR_DIALECT_HIVM_IR_HIVMPROTONOPS_H
