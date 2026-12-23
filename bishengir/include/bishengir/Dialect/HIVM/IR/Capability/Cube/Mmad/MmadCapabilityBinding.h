//===- MmadCapabilityBinding.h - Mmad request builders ----------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYBINDING_H
#define BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYBINDING_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Target/NPU/Cube/Mmad/MmadCapability.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/APInt.h"
#include <optional>

namespace mlir::hivm {

// Format fields require an in-domain value even when their presence bit is
// false. Unformatted FP8 rows match the element types instead.
inline llvm::APInt absentMmadMxFormat() {
  return llvm::APInt(64,
                     static_cast<uint64_t>(HIVMMatmulDataformat::FP8E5M2_T));
}

// Both HFusion's K and HIVM's real_k count A storage elements. Each E8M0
// scale covers 32 logical values. Packing only B does not change A's K.
inline int64_t getMmadMxScaleGroupWidth(Type aElementType, uint64_t lhsFormat) {
  constexpr auto fp4 = static_cast<uint64_t>(HIVMMatmulDataformat::FP4E2M1_T);
  constexpr auto hif4 = static_cast<uint64_t>(HIVMMatmulDataformat::HIF4_T);
  return aElementType.isInteger(8) && (lhsFormat == fp4 || lhsFormat == hif4)
             ? 16
             : 32;
}

inline bool isMmadMxKMultipleOf64(int64_t storageK, Type aElementType,
                                  const std::optional<llvm::APInt> &lhs) {
  int64_t groupWidth =
      getMmadMxScaleGroupWidth(aElementType, lhs ? lhs->getLimitedValue() : 0);
  return storageK > 0 && storageK % (2 * groupWidth) == 0;
}

} // namespace mlir::hivm

#include "bishengir/Dialect/HIVM/IR/Capability/Cube/Mmad/MmadCapabilityBinding.h.inc"

#endif // BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYBINDING_H
