//===---- Utils.cpp ---- utility of Insert Load Store for Mix CV ----------===//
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

#include "bishengir/Dialect/HIVM/Transforms/InsertLoadStoreForMixCV/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/DMA/Fixpipe/FixpipeCapabilityBinding.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"

#include "llvm/ADT/ArrayRef.h"

#include <utility>

#define DEBUG_TYPE "insert-load-store-util"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace llvm;
using bishengir::npu::FixpipeCapabilityRequestBuilder;

namespace mlir::hivm {

void ensureAllocInUbAddressSpaceIfNeeded(PatternRewriter &rewriter,
                                         memref::AllocOp allocOp) {
  auto oldType = allocOp.getType();
  if (getOptionalHIVMAddressSpace(oldType))
    return;

  auto ubSpace = rewriter.getAttr<AddressSpaceAttr>(AddressSpace::UB);
  auto newType = MemRefType::Builder(oldType).setMemorySpace(ubSpace);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.modifyOpInPlace(allocOp,
                           [&]() { allocOp.getMemref().setType(newType); });

  // Preserve view and region-argument types until memory-scope inference.
  rewriter.setInsertionPointAfter(allocOp);
  auto cast = rewriter.create<memref::MemorySpaceCastOp>(
      allocOp.getLoc(), oldType, allocOp.getMemref());
  rewriter.replaceAllUsesExcept(allocOp.getMemref(), cast.getResult(), cast);
}

bool isConstZero(Value v) {
  auto type = getElementTypeOrSelf(v);
  if (auto floatType = dyn_cast<FloatType>(type)) {
    return matchPattern(v, m_PosZeroFloat()) ||
           matchPattern(v, m_NegZeroFloat());
  } else if (auto intType = dyn_cast<IntegerType>(type)) {
    return matchPattern(v, m_Zero());
  } else {
    llvm_unreachable("unexpected type");
    return false;
  }

  auto defineOp = v.getDefiningOp();
  if (!defineOp) {
    return false;
  }

  if (auto vbrcOp = dyn_cast<VBrcOp>(defineOp)) {
    return isConstZero(vbrcOp.getSrc());
  }

  return false;
}

bool isCubeAndVectorBroadcast(VBrcOp vbrcOp) {
  auto src = vbrcOp.getSrc();
  if (utils::isScalarLike(src) && isConstZero(src))
    return true;

  return false;
}

namespace {
/// Peel `builtin.unrealized_conversion_cast` chains used as propagation
/// markers so `getTensorDynamicValues` does not build `tensor.dim` / size
/// producers that depend on downstream UB/L1 buffers or other users of the
/// same cast (avoids alloc operand cycles and dominance failures).
Value peelTensorShapeSourceForAllocSizes(Value tensorValue) {
  Value v = tensorValue;
  while (auto ucc =
             dyn_cast_or_null<UnrealizedConversionCastOp>(v.getDefiningOp()))
    v = ucc.getOperand(0);
  return v;
}
} // namespace

namespace PropagatorUtil {
namespace {

bool isCustomLikeGMAddrOperand(const Operation *op, OpOperand &operand) {
  std::optional<SmallVector<size_t>> gmAddrArgsIndices;
  if (auto customOp = dyn_cast<hivm::CustomOp>(op)) {
    gmAddrArgsIndices = customOp.getGMAddrArgsIndices();
  } else if (auto macroOp = dyn_cast<hivm::CustomMacroOp>(op)) {
    gmAddrArgsIndices = macroOp.getGMAddrArgsIndices();
  }
  if (!gmAddrArgsIndices)
    return false;
  return llvm::is_contained(*gmAddrArgsIndices, operand.getOperandNumber());
}

bool isCustomLikeTempBuffer(const Operation *op, OpOperand &operand) {
  if (auto customOp = dyn_cast<hivm::CustomOp>(op)) {
    for (auto &tempBuffer : customOp.getTempBuffersMutable())
      if (tempBuffer == operand)
        return true;
  } else if (auto macroOp = dyn_cast<hivm::CustomMacroOp>(op)) {
    for (auto &tempBuffer : macroOp.getTempBuffersMutable())
      if (tempBuffer == operand)
        return true;
  }
  return false;
}

void forEachCustomLikeTempBuffer(Operation *op,
                                 llvm::function_ref<void(OpOperand &)> fn) {
  if (auto customOp = dyn_cast<hivm::CustomOp>(op)) {
    for (auto &tempBuffer : customOp.getTempBuffersMutable())
      fn(tempBuffer);
  } else if (auto macroOp = dyn_cast<hivm::CustomMacroOp>(op)) {
    for (auto &tempBuffer : macroOp.getTempBuffersMutable())
      fn(tempBuffer);
  }
}

// The address space a custom-like op declares for its operand at `operandIdx`
// in arg_attrs, if any. Positions are laid out as [inputs..., outputs...],
// matching operand numbers.
std::optional<hivm::AddressSpace> getDeclaredAddressSpace(Operation *op,
                                                          unsigned operandIdx) {
  auto argAttrs =
      op->getAttrOfType<ArrayAttr>(CustomLikeOpInterface::kArgAttrsName);
  if (!argAttrs || operandIdx >= argAttrs.size())
    return std::nullopt;
  auto dict = dyn_cast_or_null<DictionaryAttr>(argAttrs[operandIdx]);
  if (!dict)
    return std::nullopt;
  if (auto attr = dyn_cast_or_null<hivm::AddressSpaceAttr>(
          dict.get(CustomLikeOpInterface::kAddressSpaceName)))
    return attr.getAddressSpace();
  return std::nullopt;
}

} // namespace

std::pair<TCoreType, hivm::AddressSpace>
getPropagationInfoForPipe(hivm::PIPE pipe) {
  switch (pipe) {
  case hivm::PIPE::PIPE_V:
  case hivm::PIPE::PIPE_MTE3:
    return {TCoreType::VECTOR, hivm::AddressSpace::UB};
  case hivm::PIPE::PIPE_M:
  case hivm::PIPE::PIPE_MTE1:
  case hivm::PIPE::PIPE_FIX:
    return {TCoreType::CUBE, hivm::AddressSpace::L1};
  case hivm::PIPE::PIPE_MTE2:
    return {TCoreType::CUBE_OR_VECTOR, hivm::AddressSpace::GM};
  default:
    return {TCoreType::CUBE_OR_VECTOR, hivm::AddressSpace::GM};
  }
}

CustomOpPipePropagationInfo
getCustomOpPropagationInfo(llvm::ArrayRef<hivm::PIPE> pipes) {
  assert(!pipes.empty() && "custom-like op requires at least one pipe");
  auto inPipe = pipes.front();
  auto outPipe = pipes.size() > 1 ? pipes[1] : pipes.front();
  auto [inCoreType, inAddressSpace] = getPropagationInfoForPipe(inPipe);
  auto [outCoreType, outAddressSpace] = getPropagationInfoForPipe(outPipe);
  return {inCoreType, inAddressSpace, outCoreType, outAddressSpace};
}

void insertPropagatorsForCustomLikeOp(llvm::ArrayRef<hivm::PIPE> pipes,
                                      Operation *op,
                                      PatternRewriter &rewriter) {
  auto info = getCustomOpPropagationInfo(pipes);
  auto structuredOp = cast<hivm::HIVMStructuredOp>(op);
  auto tagOperandUp = [&](OpOperand *operand, TCoreType coreType,
                          hivm::AddressSpace addressSpace) {
    if (isa<ShapedType>(operand->get().getType()))
      createPropagatorUp(operand, coreType, addressSpace, rewriter);
  };

  // In-pipe scope: values consumed by the kernel.
  for (auto *input : structuredOp.getDpsInputOperands()) {
    // GM address operands must stay on GM (e.g. indirect atomics).
    if (isCustomLikeGMAddrOperand(op, *input)) {
      tagOperandUp(input, TCoreType::CUBE_OR_VECTOR, hivm::AddressSpace::GM);
      continue;
    }
    tagOperandUp(input, info.inCoreType, info.inAddressSpace);
  }
  forEachCustomLikeTempBuffer(op, [&](OpOperand &tempBuffer) {
    tagOperandUp(&tempBuffer, info.inCoreType, info.inAddressSpace);
  });

  // Out-pipe scope: values produced by the kernel. The pipe only says how an op
  // moves data, not where it lands: an MTE2 op that writes L1 (the sparse
  // gather) would be tagged GM from its pipe alone, and ResolvePropagation
  // would then try to satisfy a local consumer with a GM load of a cbuf value,
  // which hivm.hir.load rejects. Honor an output address space declared in
  // arg_attrs over the pipe-derived default.
  auto outCoreType = info.outCoreType;
  auto outAddressSpace = info.outAddressSpace;
  for (auto &init : structuredOp.getDpsInitsMutable()) {
    auto declared = getDeclaredAddressSpace(op, init.getOperandNumber());
    if (!declared)
      continue;
    auto it = kAddressSpace2CoreType.find(*declared);
    if (it != kAddressSpace2CoreType.end()) {
      outCoreType = it->second;
      outAddressSpace = *declared;
      break;
    }
  }
  for (auto &init : structuredOp.getDpsInitsMutable())
    tagOperandUp(&init, outCoreType, outAddressSpace);
  createPropagatorsDown(structuredOp, outCoreType, outAddressSpace, rewriter);
}

LogicalResult
propagateDownForCustomLikeOp(Operation *op, OpOperand *use,
                             UnrealizedConversionCastOp propagateOp,
                             PatternRewriter &rewriter) {
  auto structuredOp = dyn_cast<hivm::HIVMStructuredOp>(op);
  if (!structuredOp)
    return failure();

  if (structuredOp.isDpsInit(use)) {
    createPropagatorUp(use, propagateOp, rewriter);
    createPropagatorsDown(structuredOp, propagateOp, rewriter);
    return success();
  }
  if (structuredOp.isDpsInput(use) || isCustomLikeTempBuffer(op, *use)) {
    createPropagatorUp(use, propagateOp, rewriter);
    return success();
  }
  return failure();
}

LogicalResult propagateUpForCustomLikeOp(Operation *op,
                                         UnrealizedConversionCastOp propagateOp,
                                         PatternRewriter &rewriter) {
  auto structuredOp = dyn_cast<hivm::HIVMStructuredOp>(op);
  if (!structuredOp)
    return failure();

  createPropagatorsDown(structuredOp, propagateOp, rewriter);
  for (auto &init : structuredOp.getDpsInitsMutable())
    createPropagatorUp(&init, propagateOp, rewriter);
  return success();
}

std::pair<TCoreType, SmallVector<hivm::AddressSpace, 2>>
extractPropagatorInfo(UnrealizedConversionCastOp propagateOp) {
  auto coreType = TCoreType::CUBE_OR_VECTOR;
  if (auto coreTypeAttr = propagateOp->getAttrOfType<hivm::TCoreTypeAttr>(
          hivm::TCoreTypeAttr::name))
    coreType = coreTypeAttr.getTcoretype();
  SmallVector<hivm::AddressSpace, 2> addressSpaces;
  if (auto addressSpaceAttr =
          propagateOp->getAttrOfType<ArrayAttr>(hivm::AddressSpaceAttr::name)) {
    addressSpaces = llvm::map_to_vector(addressSpaceAttr, [](auto attr) {
      return cast<hivm::AddressSpaceAttr>(attr).getAddressSpace();
    });
  }
  return std::make_pair(coreType, addressSpaces);
}

static void updatePropagator(Operation *uccOp, StringRef directionAttrName,
                             TCoreType coreType,
                             ArrayRef<hivm::AddressSpace> addressSpaces,
                             OpBuilder &builder) {
  if (coreType != TCoreType::CUBE_OR_VECTOR) {
    uccOp->setAttr(hivm::TCoreTypeAttr::name,
                   builder.getAttr<hivm::TCoreTypeAttr>(coreType));
  }
  SmallVector<Attribute> addressSpaceAttrs;
  for (auto addressSpace : addressSpaces) {
    addressSpaceAttrs.push_back(
        builder.getAttr<hivm::AddressSpaceAttr>(addressSpace));
  }
  uccOp->setAttr(hivm::AddressSpaceAttr::name,
                 builder.getAttr<ArrayAttr>(addressSpaceAttrs));
  uccOp->setAttr(directionAttrName, builder.getUnitAttr());
}

Value createPropagator(Value v, StringRef directionAttrName, TCoreType coreType,
                       ArrayRef<hivm::AddressSpace> addressSpaces,
                       OpBuilder &builder) {
  if (!isa<ShapedType>(v.getType()))
    return v;
  auto uccOp =
      builder.create<UnrealizedConversionCastOp>(v.getLoc(), v.getType(), v);
  updatePropagator(uccOp, directionAttrName, coreType, addressSpaces, builder);
  return uccOp->getResult(0);
}

Value createPropagator(Value v, StringRef directionAttrName, TCoreType coreType,
                       OpBuilder &builder) {
  return createPropagator(v, directionAttrName, coreType, {}, builder);
}

Value createPropagator(Value v, StringRef directionAttrName,
                       ArrayRef<hivm::AddressSpace> addressSpaces,
                       OpBuilder &builder) {
  return createPropagator(v, directionAttrName, TCoreType::CUBE_OR_VECTOR,
                          addressSpaces, builder);
}

Value createPropagator(Value v, StringRef directionAttrName,
                       UnrealizedConversionCastOp propagateOp,
                       OpBuilder &builder) {
  auto [coreType, addressSpaces] = extractPropagatorInfo(propagateOp);
  return createPropagator(v, directionAttrName, coreType, addressSpaces,
                          builder);
}

void createPropagatorUp(OpOperand *operand, TCoreType coreType,
                        ArrayRef<hivm::AddressSpace> addressSpaces,
                        PatternRewriter &rewriter) {
  auto *op = operand->getOwner();
  if (op->hasAttr(kPropagateUpAttr)) {
    updatePropagator(op, kPropagateUpAttr, coreType, addressSpaces, rewriter);
    return;
  }
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  rewriter.modifyOpInPlace(op, [&]() {
    auto newOperand = createPropagator(operand->get(), kPropagateUpAttr,
                                       coreType, addressSpaces, rewriter);
    operand->set(newOperand);
  });
}

void createPropagatorUp(OpOperand *operand, TCoreType coreType,
                        PatternRewriter &rewriter) {
  createPropagatorUp(operand, coreType, {}, rewriter);
}

void createPropagatorUp(OpOperand *operand,
                        ArrayRef<hivm::AddressSpace> addressSpaces,
                        PatternRewriter &rewriter) {
  createPropagatorUp(operand, TCoreType::CUBE_OR_VECTOR, addressSpaces,
                     rewriter);
}

void createPropagatorUp(OpOperand *operand,
                        UnrealizedConversionCastOp propagateOp,
                        PatternRewriter &rewriter) {
  auto [coreType, addressSpace] = extractPropagatorInfo(propagateOp);
  createPropagatorUp(operand, coreType, addressSpace, rewriter);
}

void createPropagatorDown(Value res, TCoreType coreType,
                          ArrayRef<hivm::AddressSpace> addressSpaces,
                          PatternRewriter &rewriter) {
  if (auto *defOp = res.getDefiningOp();
      (defOp && defOp->hasAttr(kPropagateDownAttr))) {
    updatePropagator(defOp, kPropagateDownAttr, coreType, addressSpaces,
                     rewriter);
    return;
  }
  if (res.hasOneUse() && res.user_begin()->hasAttr(kPropagateDownAttr)) {
    updatePropagator(*res.user_begin(), kPropagateDownAttr, coreType,
                     addressSpaces, rewriter);
    return;
  }
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfterValue(res);
  auto newRes = createPropagator(res, kPropagateDownAttr, coreType,
                                 addressSpaces, rewriter);
  rewriter.replaceAllUsesExcept(res, newRes, newRes.getDefiningOp());
}

void createPropagatorDown(Value res, TCoreType coreType,
                          PatternRewriter &rewriter) {
  createPropagatorDown(res, coreType, {}, rewriter);
}

void createPropagatorDown(Value res, ArrayRef<hivm::AddressSpace> addressSpaces,
                          PatternRewriter &rewriter) {
  createPropagatorDown(res, TCoreType::CUBE_OR_VECTOR, addressSpaces, rewriter);
}

void createPropagatorDown(Value res, UnrealizedConversionCastOp propagateOp,
                          PatternRewriter &rewriter) {
  auto [coreType, addressSpaces] = extractPropagatorInfo(propagateOp);
  createPropagatorDown(res, coreType, addressSpaces, rewriter);
}

void createPropagatorsUp(Operation *op, TCoreType coreType,
                         ArrayRef<hivm::AddressSpace> addressSpaces,
                         PatternRewriter &rewriter) {
  for (auto &operand : op->getOpOperands())
    createPropagatorUp(&operand, coreType, addressSpaces, rewriter);
}

void createPropagatorsUp(Operation *op, TCoreType coreType,
                         PatternRewriter &rewriter) {
  createPropagatorsUp(op, coreType, {}, rewriter);
}

void createPropagatorsUp(Operation *op,
                         ArrayRef<hivm::AddressSpace> addressSpaces,
                         PatternRewriter &rewriter) {
  createPropagatorsUp(op, TCoreType::CUBE_OR_VECTOR, addressSpaces, rewriter);
}

void createPropagatorsUp(Operation *op, UnrealizedConversionCastOp propagateOp,
                         PatternRewriter &rewriter) {
  auto [coreType, addressSpaces] = extractPropagatorInfo(propagateOp);
  createPropagatorsUp(op, coreType, addressSpaces, rewriter);
}

void createPropagatorsDown(Operation *op, TCoreType coreType,
                           ArrayRef<hivm::AddressSpace> addressSpaces,
                           PatternRewriter &rewriter) {
  for (auto res : op->getResults())
    createPropagatorDown(res, coreType, addressSpaces, rewriter);
}

void createPropagatorsDown(Operation *op, TCoreType coreType,
                           PatternRewriter &rewriter) {
  createPropagatorsDown(op, coreType, {}, rewriter);
}

void createPropagatorsDown(Operation *op,
                           ArrayRef<hivm::AddressSpace> addressSpaces,
                           PatternRewriter &rewriter) {
  createPropagatorsDown(op, TCoreType::CUBE_OR_VECTOR, addressSpaces, rewriter);
}

void createPropagatorsDown(Operation *op,
                           UnrealizedConversionCastOp propagateOp,
                           PatternRewriter &rewriter) {
  auto [coreType, addressSpace] = extractPropagatorInfo(propagateOp);
  createPropagatorsDown(op, coreType, addressSpace, rewriter);
}

namespace {

struct RegionFlowEdge {
  OpOperand *operand;
  Value input;
};

static SmallVector<OpOperand *> operandsToOpOperands(OperandRange operands) {
  OpOperand *values = operands.getBase();
  SmallVector<OpOperand *> opOperands;
  opOperands.reserve(operands.size());
  for (unsigned i = 0, e = operands.size(); i < e; ++i)
    opOperands.push_back(&values[i]);
  return opOperands;
}

static void appendRegionFlowEdges(OperandRange operands, ValueRange inputs,
                                  SmallVectorImpl<RegionFlowEdge> &edges) {
  if (operands.empty() || inputs.empty())
    return;
  assert(operands.size() == inputs.size() &&
         "RegionBranch forwarded operands and successor inputs must match");
  for (auto [operand, input] :
       llvm::zip(operandsToOpOperands(operands), inputs))
    edges.push_back({operand, input});
}

static void collectRegionFlowEdges(RegionBranchOpInterface branch,
                                   SmallVectorImpl<RegionFlowEdge> &edges) {
  SmallVector<RegionSuccessor, 2> entrySuccessors;
  branch.getSuccessorRegions(RegionBranchPoint::parent(), entrySuccessors);
  for (RegionSuccessor &entrySuccessor : entrySuccessors) {
    appendRegionFlowEdges(branch.getEntrySuccessorOperands(entrySuccessor),
                          entrySuccessor.getSuccessorInputs(), edges);
  }

  for (Region &region : branch->getRegions()) {
    SmallVector<RegionSuccessor, 2> successorRegions;
    branch.getSuccessorRegions(region, successorRegions);
    for (RegionSuccessor &successorRegion : successorRegions) {
      for (Block &block : region) {
        auto terminator =
            dyn_cast<RegionBranchTerminatorOpInterface>(block.getTerminator());
        if (!terminator)
          continue;
        appendRegionFlowEdges(terminator.getSuccessorOperands(successorRegion),
                              successorRegion.getSuccessorInputs(), edges);
      }
    }
  }
}

static DenseSet<Value> collectComponentValues(ArrayRef<RegionFlowEdge> edges,
                                              Value seed) {
  DenseSet<Value> visited;
  SmallVector<Value> worklist{seed};
  visited.insert(seed);
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (const RegionFlowEdge &edge : edges) {
      Value other;
      if (edge.operand->get() == cur)
        other = edge.input;
      else if (edge.input == cur)
        other = edge.operand->get();
      else
        continue;
      if (visited.insert(other).second)
        worklist.push_back(other);
    }
  }
  return visited;
}

static PropagatorSiteSet
buildSiteSetForComponent(ArrayRef<RegionFlowEdge> edges,
                         const DenseSet<Value> &component) {
  PropagatorSiteSet sites;
  for (const RegionFlowEdge &edge : edges) {
    if (!component.contains(edge.operand->get()) &&
        !component.contains(edge.input))
      continue;
    sites.addUp(edge.operand);
    sites.addDown(edge.input);
  }
  return sites;
}

} // namespace

FailureOr<PropagatorSiteSet>
collectRelatedPropagatorSites(RegionBranchOpInterface branch, Value seed) {
  SmallVector<RegionFlowEdge> edges;
  collectRegionFlowEdges(branch, edges);

  bool seedOnEdge = llvm::any_of(edges, [&](const RegionFlowEdge &edge) {
    return edge.operand->get() == seed || edge.input == seed;
  });
  if (!seedOnEdge)
    return failure();

  return buildSiteSetForComponent(edges, collectComponentValues(edges, seed));
}

SmallVector<PropagatorSiteSet>
collectIndependentPropagatorSiteGroups(RegionBranchOpInterface branch) {
  SmallVector<RegionFlowEdge> edges;
  collectRegionFlowEdges(branch, edges);

  DenseSet<Value> covered;
  SmallVector<PropagatorSiteSet> groups;
  for (const RegionFlowEdge &edge : edges) {
    for (Value seed : {edge.operand->get(), edge.input}) {
      if (!seed || covered.contains(seed))
        continue;
      DenseSet<Value> component = collectComponentValues(edges, seed);
      for (Value v : component)
        covered.insert(v);
      groups.push_back(buildSiteSetForComponent(edges, component));
    }
  }
  return groups;
}

TCoreType getCoreType(UnrealizedConversionCastOp op) {
  auto coreTypeAttr =
      op->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  if (!coreTypeAttr)
    return TCoreType::CUBE_OR_VECTOR;
  return coreTypeAttr.getTcoretype();
}

SmallVector<hivm::AddressSpace, 2>
getAddressSpace(UnrealizedConversionCastOp op) {
  auto addressSpaceAttr =
      op->getAttrOfType<ArrayAttr>(hivm::AddressSpaceAttr::name);
  if (!addressSpaceAttr)
    return {};
  return llvm::map_to_vector(addressSpaceAttr, [](auto attr) {
    return cast<hivm::AddressSpaceAttr>(attr).getAddressSpace();
  });
}

UnrealizedConversionCastOp getUpPropagator(OpOperand *operand) {
  auto defOp = operand->get().getDefiningOp<UnrealizedConversionCastOp>();
  if (defOp && defOp->hasAttr(kPropagateUpAttr))
    return defOp;
  return nullptr;
}

UnrealizedConversionCastOp getUpPropagator(OpResult result) {
  if (!result.hasOneUse())
    return nullptr;
  auto propagateOp = dyn_cast<UnrealizedConversionCastOp>(*result.user_begin());
  if (propagateOp && propagateOp->hasAttr(kPropagateUpAttr))
    return propagateOp;
  return nullptr;
}

UnrealizedConversionCastOp getDownPropagator(OpResult result) {
  if (!result.hasOneUse())
    return nullptr;
  auto propagateOp = dyn_cast<UnrealizedConversionCastOp>(*result.user_begin());
  if (propagateOp && propagateOp->hasAttr(kPropagateDownAttr))
    return propagateOp;
  return nullptr;
}

UnrealizedConversionCastOp getDownPropagator(Value value) {
  if (auto propagateOp = value.getDefiningOp<UnrealizedConversionCastOp>();
      propagateOp && propagateOp->hasAttr(kPropagateDownAttr))
    return propagateOp;
  for (Operation *user : value.getUsers()) {
    auto propagateOp = dyn_cast<UnrealizedConversionCastOp>(user);
    if (propagateOp && propagateOp->hasAttr(kPropagateDownAttr))
      return propagateOp;
  }
  return nullptr;
}

UnrealizedConversionCastOp getUpSiteRequirement(OpOperand *operand) {
  if (auto up = getUpPropagator(operand))
    return up;
  auto defOp = operand->get().getDefiningOp<UnrealizedConversionCastOp>();
  if (defOp && defOp->hasAttr(kPropagateDownAttr))
    return defOp;
  return nullptr;
}

UnrealizedConversionCastOp getDownSiteRequirement(Value value) {
  if (auto down = getDownPropagator(value))
    return down;
  for (Operation *user : value.getUsers()) {
    auto propagateOp = dyn_cast<UnrealizedConversionCastOp>(user);
    if (propagateOp && propagateOp->hasAttr(kPropagateUpAttr))
      return propagateOp;
  }
  return nullptr;
}

bool haveSamePropagation(UnrealizedConversionCastOp lhs,
                         UnrealizedConversionCastOp rhs) {
  return extractPropagatorInfo(lhs) == extractPropagatorInfo(rhs);
}

hivm::StoreOp insertStore(Value value, Location loc,
                          PatternRewriter &rewriter) {
  Type type = value.getType();
  auto tensorType = dyn_cast<TensorType>(type);
  if (!tensorType) {
    Value storeInit = utils::createEmptyOp(rewriter, loc, value);
    return rewriter.create<hivm::StoreOp>(loc, TypeRange(), value, storeInit);
  }
  Value storeInit = getLocalWorkSpaceTensor(
      rewriter, value.getLoc(), tensorType.getShape(),
      hivm::getTensorDynamicValues(rewriter, value.getLoc(), value),
      tensorType.getElementType());
  auto storeOp =
      rewriter.create<hivm::StoreOp>(loc, TypeRange(type), value, storeInit);
  storeOp->setAttr(hivm::kInsertedStoreAttr::name, rewriter.getUnitAttr());
  return storeOp;
}

hivm::LoadOp insertLoad(Value value, Location loc, PatternRewriter &rewriter) {
  Type type = value.getType();
  Type elemType = getElementTypeOrSelf(type);
  bool isBufferized = !isa<TensorType>(type);

  Value loadInit = mlir::utils::createEmptyOpWithTargetElemType(
      rewriter, loc, value, elemType, MemRefLayoutAttrInterface{});
  auto loadOp = rewriter.create<hivm::LoadOp>(
      loc, isBufferized ? TypeRange() : TypeRange(type), value, loadInit);
  loadOp->setAttr(hivm::kInsertedLoadAttr::name, rewriter.getUnitAttr());
  return loadOp;
}

static bool insertedFixpipeIsNative(FixpipeOp fixpipeOp, FixpipeDMAMode dmaMode,
                                    AddressSpace addressSpace) {
  std::optional<FixpipeCapabilityRequestBuilder> builder =
      FixpipeCapabilityRequestBuilder::from(fixpipeOp);
  if (!builder)
    return false;
  builder->dmaMode(dmaMode);
  builder->srcAddressSpace(AddressSpace::L0C);
  builder->dstAddressSpace(addressSpace);
  const ModuleTargetAnalysis *targets = ModuleTargetAnalysisScope::current();
  std::optional<CachedModuleTarget> cached =
      targets ? targets->lookup(fixpipeOp) : std::nullopt;
  if (!cached)
    return false;
  auto storage = builder->build();
  return bishengir::npu::queryNativeSupport(cached->architecture,
                                            storage.getRequest()) ==
         bishengir::npu::NativeSupport::Native;
}

static void requireInsertedFixpipeNative(FixpipeOp fixpipeOp,
                                         FixpipeDMAMode dmaMode,
                                         AddressSpace addressSpace) {
  if (insertedFixpipeIsNative(fixpipeOp, dmaMode, addressSpace))
    return;
  fixpipeOp.emitError("inserted fixpipe is not Native for dma_mode ")
      << stringifyFixpipeDMAMode(dmaMode);
  llvm::report_fatal_error("inserted fixpipe is not Native");
}

static FixpipeDMAMode getInsertedFixpipeDmaMode(Value src, Value dst,
                                                bool inferFixpipeDmaMode) {
  if (!inferFixpipeDmaMode)
    return FixpipeDMAMode::NZ2ND;

  auto srcType = dyn_cast<ShapedType>(src.getType());
  auto dstType = dyn_cast<ShapedType>(dst.getType());
  if (!srcType || !dstType)
    return FixpipeDMAMode::NZ2ND;

  if (srcType.hasRank() && dstType.hasRank() &&
      succeeded(
          verifyCompatibleShape(srcType.getShape(), dstType.getShape()))) {
    // For same-shape cases, use rank to distinguish ND-like tensors.
    // A 2D destination is treated as ND; otherwise keep normal mode.
    if (dstType.getRank() == 2)
      return FixpipeDMAMode::NZ2ND;
    return FixpipeDMAMode::NZ2NZ;
  }

  return FixpipeDMAMode::NZ2ND;
}

hivm::FixpipeOp insertFixpipe(Value value, Location loc,
                              PatternRewriter &rewriter,
                              hivm::AddressSpace addressSpace,
                              bool inferFixpipeDmaMode) {
  auto tensorType = cast<RankedTensorType>(value.getType());

  auto emptyOp =
      insertTensor(value, loc, rewriter, tensorType.getShape(), addressSpace);

  // Keep the rank-2 tensor through propagation. An L1 destination is tagged
  // NZ2NZ so the later rewrite can select it by DMA mode alone.
  auto dmaMode =
      addressSpace == hivm::AddressSpace::L1
          ? FixpipeDMAMode::NZ2NZ
          : getInsertedFixpipeDmaMode(value, emptyOp, inferFixpipeDmaMode);
  auto dmaModeAttr = FixpipeDMAModeAttr::get(rewriter.getContext(), dmaMode);
  auto fixpipeOp = rewriter.create<hivm::FixpipeOp>(
      loc, TypeRange(tensorType), value, emptyOp, dmaModeAttr,
      /*dual_dst_mode=*/nullptr, /*sub_block_idx=*/nullptr,
      /*pre_quant=*/nullptr, /*pre_relu=*/nullptr, /*channel_split=*/nullptr);
  requireInsertedFixpipeNative(fixpipeOp, dmaMode, addressSpace);
  fixpipeOp->setAttr(hivm::kInsertedFixpipeAttr::name, rewriter.getUnitAttr());
  if (fixpipeOp->getParentOfType<scf::ForOp>()) {
    fixpipeOp->setAttr(fixpipeDoNotMoveOutOfScfFor, rewriter.getBoolAttr(true));
  }
  return fixpipeOp;
}

/// Creates a memref allocation with the specified address space. Dynamic
/// buffer sizes are inferred later by hivm-infer-buffer-size.
AllocationResult
createAddressSpaceAllocation(PatternRewriter &rewriter, Location loc,
                             ArrayRef<int64_t> shape, Type elemType,
                             ValueRange dynamicSizes, AddressSpace addrSpace) {
  MLIRContext *ctx = rewriter.getContext();

  auto spaceAttr = AddressSpaceAttr::get(ctx, addrSpace);
  auto spacedType = MemRefType::get(shape, elemType, nullptr, spaceAttr);
  auto plainType = MemRefType::get(shape, elemType);

  Value alloc = rewriter.create<memref::AllocOp>(loc, spacedType, dynamicSizes);

  Value cast =
      rewriter.create<memref::MemorySpaceCastOp>(loc, plainType, alloc);

  return {alloc, cast};
}

/// Creates a UB (Unified Buffer) allocation matching `tensorValue`'s shape,
/// including dynamic extents.
AllocationResult createUBAllocation(PatternRewriter &rewriter, Location loc,
                                    Value tensorValue) {
  auto tensorType = cast<RankedTensorType>(tensorValue.getType());
  Value shapeSource = peelTensorShapeSourceForAllocSizes(tensorValue);
  SmallVector<Value> dynamicSizes =
      hivm::getTensorDynamicValues(rewriter, loc, shapeSource);
  return createAddressSpaceAllocation(rewriter, loc, tensorType.getShape(),
                                      tensorType.getElementType(), dynamicSizes,
                                      AddressSpace::UB);
}

/// Creates an L1 allocation matching `tensorValue`'s shape, including dynamic
/// extents.
AllocationResult createL1Allocation(PatternRewriter &rewriter, Location loc,
                                    Value tensorValue) {
  auto tensorType = cast<RankedTensorType>(tensorValue.getType());
  Value shapeSource = peelTensorShapeSourceForAllocSizes(tensorValue);
  SmallVector<Value> dynamicSizes =
      hivm::getTensorDynamicValues(rewriter, loc, shapeSource);
  return createAddressSpaceAllocation(rewriter, loc, tensorType.getShape(),
                                      tensorType.getElementType(), dynamicSizes,
                                      AddressSpace::L1);
}

std::tuple<AllocationResult, bufferization::ToTensorOp>
insertTightCoupledBufferToL1(Value value, Location loc,
                             PatternRewriter &rewriter) {
  rewriter.setInsertionPointAfterValue(value);
  auto tensorType = cast<RankedTensorType>(value.getType());
  auto allocationResult = createL1Allocation(rewriter, loc, value);
  auto [l1Memref, plainMemref] = allocationResult;

  auto toTensorOp = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, plainMemref,
      /*restrict=*/true, /*writable=*/true);
  return std::make_tuple(allocationResult, toTensorOp);
}

std::tuple<AllocationResult, bufferization::ToTensorOp>
insertTightCoupledBufferToUB(Value value, Location loc,
                             PatternRewriter &rewriter) {
  rewriter.setInsertionPointAfterValue(value);

  auto resultType = cast<RankedTensorType>(value.getType());

  auto coupledBuffer = createUBAllocation(rewriter, loc, value);
  auto [ubMemref, plainMemref] = coupledBuffer;

  // Convert memref back to tensor for users
  auto toTensorOp = rewriter.create<bufferization::ToTensorOp>(
      loc, resultType, plainMemref,
      /*restrict=*/true, /*writable=*/true);
  return std::make_tuple(coupledBuffer, toTensorOp);
}

tensor::EmptyOp insertTensor(Value value, Location loc,
                             PatternRewriter &rewriter,
                             ArrayRef<int64_t> maybeStaticTotalSize,
                             hivm::AddressSpace addressSpace) {
  auto emptyOp = utils::createEmptyOp(rewriter, loc, value)
                     .getDefiningOp<tensor::EmptyOp>();
  assert(emptyOp && "EmptyOp/AllocOp is not created");
  emptyOp->setAttr(hivm::kInsertedTensorAttr::name, rewriter.getUnitAttr());
  emptyOp->setAttr(hivm::AddressSpaceAttr::name,
                   rewriter.getAttr<hivm::AddressSpaceAttr>(addressSpace));
  return emptyOp;
}

std::pair<hivm::StoreOp, hivm::LoadOp>
insertStoreAndLoad(Value value, Location loc, PatternRewriter &rewriter) {
  Type type = value.getType();
  bool isBufferized = !isa<TensorType>(type);
  auto storeOp = insertStore(value, loc, rewriter);
  auto loadOp = insertLoad(
      isBufferized ? storeOp.getDst() : storeOp.getResult(0), loc, rewriter);
  return std::make_pair(storeOp, loadOp);
}

} // namespace PropagatorUtil

template <typename... Args>
static void printPropagator(StringRef prefix, TCoreType coreType,
                            ArrayRef<hivm::AddressSpace> addressSpaces,
                            Args &&...args);
template <typename... Args>
static void printPropagator(StringRef prefix, UnrealizedConversionCastOp op,
                            Args &&...args);
static void printPropagator() {}

template <typename... Args>
static void printPropagator(StringRef prefix, TCoreType coreType,
                            ArrayRef<hivm::AddressSpace> addressSpaces,
                            Args &&...args) {
  LDBG(prefix << " core type: " << coreType);
  LDBG(prefix << " address space: "
              << utils::debugger::to_string(addressSpaces));
  printPropagator(std::forward<Args>(args)...);
}

template <typename... Args>
static void printPropagator(StringRef prefix, UnrealizedConversionCastOp op,
                            Args &&...args) {
  auto coreType = PropagatorUtil::getCoreType(op);
  auto addressSpace = PropagatorUtil::getAddressSpace(op);
  printPropagator(prefix, coreType, addressSpace, std::forward<Args>(args)...);
}

template <typename... Args>
static WalkResult verifyFail(StringRef msg, Args &&...args) {
  LDBG("Failed to verify: " << msg);
  printPropagator(std::forward<Args>(args)...);
  return WalkResult::interrupt();
}

template <typename... Args>
static WalkResult verifyFail(Operation *op, StringRef msg, Args &&...args) {
  LDBG("Failed to verify(" << op->getName() << "): " << msg);
  LDBG(*op);
  printPropagator(std::forward<Args>(args)...);
  return WalkResult::interrupt();
}

template <typename... Args>
static WalkResult verifyFail(Value upOp, Operation *downOp, StringRef msg,
                             Args &&...args) {
  std::string upOpInfo;
  llvm::raw_string_ostream rso(upOpInfo);
  if (auto *defOp = upOp.getDefiningOp()) {
    rso << defOp->getName().getStringRef();
  } else {
    auto blockArg = cast<BlockArgument>(upOp);
    auto *parentOp = blockArg.getParentBlock()->getParentOp();
    rso << blockArg.getArgNumber() << "th BlockArgument of "
        << parentOp->getName();
  }
  LDBG("Failed to verify(" << upOpInfo << " -> " << downOp->getName()
                           << "): " << msg);
  LDBG(upOp);
  LDBG(*downOp);
  printPropagator(std::forward<Args>(args)...);
  return WalkResult::interrupt();
}

static WalkResult verifyUpPropagator(UnrealizedConversionCastOp upPropOp) {
  auto srcUpPropVal = upPropOp.getInputs()[0];
  if (srcUpPropVal.getDefiningOp<tensor::EmptyOp>())
    return WalkResult::advance();
  auto downPropOp = srcUpPropVal.getDefiningOp<UnrealizedConversionCastOp>();
  if (!downPropOp || !downPropOp->hasAttr(kPropagateDownAttr)) {
    if (upPropOp.getInputs()[0].getType().isIntOrIndexOrFloat())
      return WalkResult::advance();
    return verifyFail(upPropOp, "Up propagation is not done correctly");
  }
  if (!upPropOp->hasOneUse())
    return verifyFail(upPropOp, "Up propagation has several use");
  auto [upCoreType, upAddressSpace] =
      PropagatorUtil::extractPropagatorInfo(upPropOp);
  auto [downCoreType, downAddressSpace] =
      PropagatorUtil::extractPropagatorInfo(downPropOp);
  if (upCoreType == downCoreType || upCoreType == TCoreType::CUBE_AND_VECTOR ||
      downCoreType == TCoreType::CUBE_AND_VECTOR)
    return WalkResult::advance();
  auto upOp = downPropOp.getInputs()[0];
  auto *downOp = *upPropOp->user_begin();
  return verifyFail(upOp, downOp, "Unresolved propagator conflict", "Down",
                    downPropOp, "up", upPropOp);
}

static WalkResult verifyDownPropagator(UnrealizedConversionCastOp downPropOp) {
  if (downPropOp->getResultTypes()[0].isIntOrIndexOrFloat())
    return WalkResult::advance();
  for (auto *user : downPropOp->getUsers()) {
    auto upPropOp = dyn_cast<UnrealizedConversionCastOp>(user);
    if (!upPropOp || !upPropOp->hasAttr(kPropagateUpAttr)) {
      return verifyFail(downPropOp, "Down propagation is not done correctly");
    }
  }
  return WalkResult::advance();
}

LogicalResult verifyPropagation(func::FuncOp funcOp) {
  auto walkResult = funcOp.walk([&](Operation *op) -> WalkResult {
    if (auto uccOp = dyn_cast<UnrealizedConversionCastOp>(op)) {
      LDBG("Verifying propagator: " << *op);
      if (op->hasAttr(kPropagateUpAttr))
        return verifyUpPropagator(uccOp);
      if (op->hasAttr(kPropagateDownAttr))
        return verifyDownPropagator(uccOp);
      return verifyFail(op, "UccOp must be propagator");
    }
    return WalkResult::advance();
  });
  if (walkResult.wasInterrupted())
    return failure();
  return success();
}

} // namespace mlir::hivm
