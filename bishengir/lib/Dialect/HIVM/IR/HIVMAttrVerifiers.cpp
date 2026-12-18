//===- HIVMAttrVerifiers.cpp - Verify HIVM discardable attributes ---------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.h"
#include "bishengir/Dialect/Schedule/IR/Schedule.h"

#include <optional>

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct AttrVerifier {
  StringRef name;
  LogicalResult (*verify)(Operation *, NamedAttribute);
  // Also match values of this type to diagnose a misplaced attribute name.
  std::optional<TypeID> valueType = std::nullopt;
};

LogicalResult verifyTCoreTypeAttr(Operation *op, NamedAttribute attr) {
  auto stage = dyn_cast<sched::StageOp>(op);
  if (!stage)
    return success();
  if (attr.getName() != TCoreTypeAttr::name)
    return op->emitOpError()
           << "#hivm.tcore_type must be named " << TCoreTypeAttr::name
           << ", found " << attr.getName().getValue();
  auto placement = dyn_cast<TCoreTypeAttr>(attr.getValue());
  if (!placement)
    return op->emitOpError("hivm.tcore_type requires a #hivm.tcore_type");
  TCoreType stageCore = placement.getTcoretype();
  if (stageCore != TCoreType::CUBE && stageCore != TCoreType::VECTOR)
    return success();

  WalkResult result =
      stage.getBody().walk([&](Operation *nested) -> WalkResult {
        if (nested->getDialect() != &placement.getDialect())
          return WalkResult::advance();
        // Only check core types fixed by an op trait. Skip core type inference
        // because nested ops have not been verified yet.
        auto core = hivm::detail::getStaticCoreType(nested);
        if (!core || *core == TCoreType::CUBE_OR_VECTOR || *core == stageCore)
          return WalkResult::advance();
        return nested->emitOpError()
               << "requires " << stringifyTCoreType(*core) << " execution in a "
               << stringifyTCoreType(stageCore) << " sched.stage";
      });
  return failure(result.wasInterrupted());
}

} // namespace

LogicalResult HIVMDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  static const AttrVerifier verifiers[] = {
      {TCoreTypeAttr::name, verifyTCoreTypeAttr, TCoreTypeAttr::getTypeID()},
  };
  for (const AttrVerifier &rule : verifiers) {
    if (attr.getName() != rule.name &&
        attr.getValue().getTypeID() != rule.valueType)
      continue;
    if (failed(rule.verify(op, attr)))
      return failure();
  }
  return success();
}
