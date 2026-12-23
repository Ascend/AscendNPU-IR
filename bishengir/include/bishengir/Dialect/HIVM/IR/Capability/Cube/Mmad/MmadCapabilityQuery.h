//===- MmadCapabilityQuery.h - MMAD native queries -------------*- C++ -*-===//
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
//
// Header-only Native checks. Only Native is true. A missing target is false.

#ifndef BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYQUERY_H
#define BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYQUERY_H

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/Cube/Mmad/MmadCapabilityBinding.h"
#include "bishengir/Target/NPU/NPUArchitectureFeatures.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/APInt.h"

namespace mlir {
namespace hivm {

inline bool
isNativeMmadRequest(Operation *anchor,
                    bishengir::npu::mmad::CapabilityRequestStorage storage) {
  auto architecture = hacc::utils::getEnclosingArchitecture(anchor);
  if (!architecture)
    return false;
  return bishengir::npu::mmad::queryNativeSupport(*architecture,
                                                  storage.getRequest()) ==
         bishengir::npu::mmad::NativeSupport::Native;
}

inline bool isNativeMmadMx(Operation *anchor, Type aElementType,
                           Type bElementType, Type scaleAElementType,
                           Type scaleBElementType, Type cElementType,
                           bool formatsPresent, uint64_t lhsFormat,
                           uint64_t rhsFormat, int64_t storageK,
                           bool aTranspose = false, bool bTranspose = false) {
  llvm::APInt lhs(64, lhsFormat), rhs(64, rhsFormat);
  if (!formatsPresent)
    lhs = rhs = absentMmadMxFormat();
  Type f32 = Float32Type::get(anchor->getContext());
  return isNativeMmadRequest(
      anchor,
      bishengir::npu::mmad::MmadMxCapabilityRequestBuilder::create(
          aElementType, AddressSpace::L1, bElementType, AddressSpace::L1,
          scaleAElementType, AddressSpace::L1, scaleBElementType,
          AddressSpace::L1, cElementType, AddressSpace::L0C, f32,
          AddressSpace::L1, aTranspose, bTranspose, /*biasPresent=*/false, lhs,
          rhs, formatsPresent, formatsPresent,
          isMmadMxKMultipleOf64(storageK, aElementType, lhs))
          .build());
}

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_IR_CAPABILITY_CUBE_MMAD_MMADCAPABILITYQUERY_H
