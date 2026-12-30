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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.h"
#include "bishengir/Dialect/Schedule/IR/Schedule.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/ArrayRef.h"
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

// Attribute verification runs before operand segment sizes are verified.
// Only scalar operands can carry a stage result or a pipeline iter_arg.
LogicalResult verifyScalarPlacement(sched::StageOp consumer,
                                    sched::StageOp source = {}) {
  for (Value input : consumer->getOperands()) {
    if (!input || !input.getType().isIntOrIndexOrFloat())
      continue;
    auto producer = consumer.getScalarProducer(input);
    if (!producer || (source && producer != source))
      continue;
    if (producer->getAttr(TCoreTypeAttr::name) !=
        consumer->getAttr(TCoreTypeAttr::name))
      return consumer.emitOpError("scalar transfer across core placements "
                                  "requires a buffer in writes and reads");
  }
  return success();
}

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
  if (failed(verifyScalarPlacement(stage)))
    return failure();
  // An unplaced consumer has no attribute verifier of its own. Check those
  // edges from the placed producer, including results forwarded by iter_args.
  if (stage->getBlock() && stage->getNumResults()) {
    for (auto consumer : stage->getBlock()->getOps<sched::StageOp>()) {
      if (!consumer->hasAttr(TCoreTypeAttr::name) &&
          failed(verifyScalarPlacement(consumer, stage)))
        return failure();
    }
  }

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

//===----------------------------------------------------------------------===//
// Shared verification helpers.
//
// Two orthogonal checks, each attribute verifier calls them as needed:
//   - verifyAllowedCarrier: the carrier-op whitelist;
//   - verifyValueType<AttrT>: the expected value type (UnitAttr, IntegerAttr,
//     a typed HIVM attribute, ...). UnitAttr is only one instantiation.
// Per-attribute policy stays in each named verifier below, so an attribute can
// grow extra semantic checks without touching the dispatch table or helpers.
//===----------------------------------------------------------------------===//

/// Check the attribute is attached to one of the allowed carrier ops.
LogicalResult verifyAllowedCarrier(Operation *op, NamedAttribute attr,
                                   llvm::ArrayRef<llvm::StringRef> allowed) {
  if (llvm::is_contained(allowed, op->getName().getStringRef()))
    return success();
  return op->emitOpError() << "'" << attr.getName().getValue()
                           << "' cannot be attached to '" << op->getName()
                           << "'";
}

/// Check the attribute value is of the expected type \p AttrT. \p valueMsg
/// completes the "'<name>' ..." diagnostic on a mismatch.
template <typename AttrT>
LogicalResult verifyValueType(Operation *op, NamedAttribute attr,
                              llvm::StringRef valueMsg) {
  if (isa<AttrT>(attr.getValue()))
    return success();
  return op->emitOpError() << "'" << attr.getName().getValue() << "' "
                           << valueMsg;
}

/// Diagnostic shared by all unit-valued attributes.
static constexpr llvm::StringLiteral kUnitValueMsg = "must be a unit attribute";

//===----------------------------------------------------------------------===//
// hivm.cv_pipelined_loop
//===----------------------------------------------------------------------===//

LogicalResult verifyCvPipelinedLoopAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr, {scf::ForOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.preload_local_buffer
//===----------------------------------------------------------------------===//

LogicalResult verifyPreloadLocalBufferAttr(Operation *op, NamedAttribute attr) {
  // annotation.mark is the current carrier; hivm.hir.pointer_cast is kept for
  // the legacy form still read by CreatePreload.
  if (failed(verifyAllowedCarrier(op, attr,
                                  {annotation::MarkOp::getOperationName(),
                                   hivm::PointerCastOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.cv_pipelined_multi_buffer
//===----------------------------------------------------------------------===//

LogicalResult verifyCvPipelinedMultiBufferAttr(Operation *op,
                                               NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr,
                                  {annotation::MarkOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.independent_preload_prefix
//===----------------------------------------------------------------------===//

LogicalResult verifyIndependentPreloadPrefixAttr(Operation *op,
                                                 NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {scope::ScopeOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.preload_workspace
//===----------------------------------------------------------------------===//

LogicalResult verifyPreloadWorkspaceAttr(Operation *op, NamedAttribute attr) {
  // Attached to assorted buffer-defining ops, so no carrier whitelist.
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.load_preload
//===----------------------------------------------------------------------===//

LogicalResult verifyLoadPreloadAttr(Operation *op, NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {scope::ScopeOp::getOperationName()})))
    return failure();
  return verifyValueType<IntegerAttr>(op, attr, "must be an integer attribute");
}

//===----------------------------------------------------------------------===//
// hivm.has_loop_carried_dep
//===----------------------------------------------------------------------===//

LogicalResult verifyHasLoopCarriedDepAttr(Operation *op, NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {scope::ScopeOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.legacy-cv-pipeline
//===----------------------------------------------------------------------===//

LogicalResult verifyLegacyCVPipelineAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr, {scf::ForOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.cube_only / hivm.vec_only
//===----------------------------------------------------------------------===//

LogicalResult verifyCoreOnlyAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr, {scf::IfOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.inserted-copy
//===----------------------------------------------------------------------===//

LogicalResult verifyInsertedCopyAttr(Operation *op, NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {hivm::CopyOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.inserted-load / hivm.inserted-store
//===----------------------------------------------------------------------===//

LogicalResult verifyInsertedLoadAttr(Operation *op, NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {hivm::LoadOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

LogicalResult verifyInsertedStoreAttr(Operation *op, NamedAttribute attr) {
  if (failed(
          verifyAllowedCarrier(op, attr, {hivm::StoreOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.tightly_coupled_buffer
//===----------------------------------------------------------------------===//

LogicalResult verifyTightlyCoupledBufferAttr(Operation *op,
                                             NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr,
                                  {annotation::MarkOp::getOperationName()})))
    return failure();
  return verifyValueType<hivm::HIVMTightlyCoupledBufferAttr>(
      op, attr,
      "must be a #hivm.tightly_coupled_buffer<...> value (a buffer id)");
}

//===----------------------------------------------------------------------===//
// hivm.tcore_type_marker
//===----------------------------------------------------------------------===//

LogicalResult verifyTCoreTypeMarkerAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr,
                                  {annotation::MarkOp::getOperationName()})))
    return failure();
  return verifyValueType<hivm::TCoreTypeMarkerAttr>(
      op, attr, "must be a #hivm.tcore_type_marker<...> value (a core type)");
}

//===----------------------------------------------------------------------===//
// hivm.inserted-tensor
//===----------------------------------------------------------------------===//

LogicalResult verifyInsertedTensorAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr,
                                  {tensor::EmptyOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.proton_outer_drain
//===----------------------------------------------------------------------===//

LogicalResult verifyProtonOuterDrainAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr, {CustomOp::getOperationName()})))
    return failure();
  return verifyValueType<UnitAttr>(op, attr, kUnitValueMsg);
}

//===----------------------------------------------------------------------===//
// hivm.multi_buffer
//===----------------------------------------------------------------------===//

LogicalResult verifyMultiBufferAttr(Operation *op, NamedAttribute attr) {
  if (failed(verifyAllowedCarrier(op, attr,
                                  {annotation::MarkOp::getOperationName()})))
    return failure();
  // Beyond the generic value-type check: the slot count must be a signless i32
  // and at least 1, so this attribute keeps its own value logic.
  auto intAttr = dyn_cast<IntegerAttr>(attr.getValue());
  if (!intAttr || !intAttr.getType().isSignlessInteger(32))
    return op->emitOpError()
           << "'hivm.multi_buffer' must be an i32 integer attribute";
  if (intAttr.getInt() < 1)
    return op->emitOpError()
           << "'hivm.multi_buffer' must be >= 1, got " << intAttr.getInt();
  return success();
}

} // namespace

LogicalResult HIVMDialect::verifyOperationAttribute(Operation *op,
                                                    NamedAttribute attr) {
  static const AttrVerifier verifiers[] = {
      {TCoreTypeAttr::name, verifyTCoreTypeAttr, TCoreTypeAttr::getTypeID()},
      {CVPipelinedLoopAttr::name, verifyCvPipelinedLoopAttr},
      {PreloadLocalBufferAttr::name, verifyPreloadLocalBufferAttr},
      {CVPipelinedMultiBufferAttr::name, verifyCvPipelinedMultiBufferAttr},
      {"hivm.independent_preload_prefix", verifyIndependentPreloadPrefixAttr},
      {PreloadWorkspaceAttr::name, verifyPreloadWorkspaceAttr},
      {LoadPreloadAttr::name, verifyLoadPreloadAttr},
      {"hivm.has_loop_carried_dep", verifyHasLoopCarriedDepAttr},
      {LegacyCVPipelineAttr::name, verifyLegacyCVPipelineAttr},
      {kCubeOnlyAttrName, verifyCoreOnlyAttr},
      {kVecOnlyAttrName, verifyCoreOnlyAttr},
      {kInsertedCopyAttr::name, verifyInsertedCopyAttr},
      {kInsertedLoadAttr::name, verifyInsertedLoadAttr},
      {kInsertedStoreAttr::name, verifyInsertedStoreAttr},
      {HIVMTightlyCoupledBufferAttr::name, verifyTightlyCoupledBufferAttr},
      {TCoreTypeMarkerAttr::name, verifyTCoreTypeMarkerAttr},
      {kInsertedTensorAttr::name, verifyInsertedTensorAttr},
      {MultiBufferAttr::name, verifyMultiBufferAttr},
      {ProtonOuterDrainAttr::name, verifyProtonOuterDrainAttr},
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
