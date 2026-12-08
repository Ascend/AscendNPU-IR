//===- Collapser.cpp ------------------------------------------------------===//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Transforms/Flattener/Flattener.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Tensor/Transforms/PropagateReshape/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "llvm/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::hfusion;
using namespace mlir::hfusion::reshape_utils;
using namespace mlir::utils::debugger;
using namespace mlir::tensor::reshape_utils;

#define DEBUG_TYPE "flattener-collapser"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace hfusion {
namespace detail {

using CollapseGroup = SmallVector<ReassociationIndices>;
// Collapse Group Utils

bool Flattener::hasCollapseGroup(Value res) const {
  return valueToDimIndicesIndex_.count(res);
}

// given a value, if the collapse mapping exist
// Will return the collapse group:
// 1024x1024x1024
// ->
// 1048576x1024
//
// will be [[0, 1], [2]]
CollapseGroup Flattener::getCollapseGroup(Value res) const {
  assert(hasCollapseGroup(res) && "collapse group doesn't exist");
  const auto args = getValueDimIndices(res);
  if (args.empty())
    return {};

  CollapseGroup indices;
  ReassociationIndices currentIndices;
  currentIndices.push_back(0);
  for (size_t i = 1; i < args.size(); ++i) {
    if (isConnected_[args[i - 1]].rightConnected &&
        isConnected_[args[i]].leftConnected) {
      currentIndices.push_back(i);
    } else {
      indices.push_back(currentIndices);
      currentIndices.clear();
      currentIndices.push_back(i);
    }
  }
  assert(!currentIndices.empty());
  indices.push_back(currentIndices);

  LLVM_DEBUG(for (auto a : indices) {
    for (auto b : a) {
      llvm::dbgs() << b << " ";
    }
    llvm::dbgs() << "\n";
  });
  return indices;
}

// This function receive a value and return the expanded shape mixed size
// output shape conclusion from the equivalentDsu_
SmallVector<OpFoldResult> Flattener::getFlattenMixedSizes(Value res) const {
  OpBuilder builder(op_);
  if (!valueToDimIndicesIndex_.count(res))
    return {};
  const auto args = getValueDimIndices(res);
  if (args.empty())
    return {};
  SmallVector<OpFoldResult> outputShape;

  LDBG("[Mixed size] " << res);
  for (const auto &[idx, elem] : llvm::enumerate(args)) {
    auto [minParent, shape] = equivalentDsu_->getMinParentAndShapePair(elem);
    LLVM_DEBUG(llvm::dbgs() << minParent.first << " " << minParent.second << " "
                            << shape << "\n";);
    if (shape != ShapedType::kDynamic) {
      setInsertionPointBeforeValue(builder, res);
      outputShape.push_back(builder.getIndexAttr(shape));
    } else {
      // Get the minParent
      if (minParent.first < static_cast<int64_t>(argumentList_.size())) {
        auto &inferrableArg = argumentList_[minParent.first];
        LDBG("[Inferrable arg] " << inferrableArg);
        builder.setInsertionPointAfterValue(inferrableArg);
        if (isa<RankedTensorType>(inferrableArg.getType())) {
          outputShape.push_back(
              tensor::getMixedSize(builder, inferrableArg.getLoc(),
                                   inferrableArg, minParent.second));
        } else {
          assert(isa<MemRefType>(inferrableArg.getType()));
          outputShape.push_back(
              memref::getMixedSize(builder, inferrableArg.getLoc(),
                                   inferrableArg, minParent.second));
        }
      } else {
        Operation *valueOwner = res.getDefiningOp();
        // Replaced slice operations can temporarily have a collapsed result
        // type but their original slice operands. Reification asserts on that
        // rank mismatch, so recover original-axis sizes before invoking it.
        if (auto recovered = tryGetOriginalSliceMixedSizes(res)) {
          if (recovered->size() == args.size())
            return *recovered;
        }
        ReifiedRankedShapedTypeDims reifiedDims;
        auto reifyRes = reifyResultShapes(builder, valueOwner, reifiedDims);
        if (succeeded(reifyRes) &&
            cast<OpResult>(res).getResultNumber() < reifiedDims.size() &&
            idx < reifiedDims[cast<OpResult>(res).getResultNumber()].size()) {
          auto reifiedDim =
              reifiedDims[cast<OpResult>(res).getResultNumber()][idx];
          outputShape.push_back(reifiedDim);
          continue;
        }
        if (valueReplacement.count(res)) {
          OpResult replacementValue = cast<OpResult>(valueReplacement.at(res));
          reifyRes = reifyResultShapes(builder, replacementValue.getOwner(),
                                       reifiedDims);
          if (succeeded(reifyRes) &&
              replacementValue.getResultNumber() < reifiedDims.size() &&
              idx < reifiedDims[replacementValue.getResultNumber()].size()) {
            auto reifiedDim =
                reifiedDims[replacementValue.getResultNumber()][idx];
            outputShape.push_back(reifiedDim);
            continue;
          }
        }
        LDBG("[Parent not part of args, not reified size] " << res << " "
                                                            << idx);
        report_fatal_error(
            "Flattener::getFlattenMixedSizes Cant get shape of mixed size");
      }
    }
  }
  return outputShape;
}

void Flattener::collectOperations(Operation *op,
                                  SetVector<Operation *> &operations) {
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (!ifOp.getThenRegion().empty()) {
      for (Operation &blockOp : *ifOp.thenBlock()) {
        collectOperations(&blockOp, operations);
      }
    }
    if (ifOp.elseBlock()) {
      for (Operation &blockOp : *ifOp.elseBlock()) {
        collectOperations(&blockOp, operations);
      }
    }
    operations.insert(ifOp);
    return;
  }

  // default: pre-order
  operations.insert(op);
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &blockOp : block) {
        collectOperations(&blockOp, operations);
      }
    }
  }
}

void Flattener::adjustOperations() {
  // Keep the source-to-result axis mapping while slice types are still intact.
  op_->walk([&](Operation *op) {
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
      sliceDroppedDims_[op] = slice.getDroppedDims();
    else if (auto subview = dyn_cast<memref::SubViewOp>(op))
      sliceDroppedDims_[op] = subview.getDroppedDims();
  });
  OpBuilder builder(op_);
  LLVM_DEBUG(llvm::dbgs() << "Adjusting block arguments\n");
  for (auto &arg : argumentList_) {
    collapserForArg(arg, builder);
  }
  LLVM_DEBUG(dumpModuleOP(););

  LLVM_DEBUG(llvm::dbgs() << "Adjusting other operations\n");
  flattenerWorkList.clear();
  collectOperations(op_, flattenerWorkList);
  while (!flattenerWorkList.empty()) {
    Operation *op = flattenerWorkList.front();
    LDBG("[Iterating collapser] " << *op);
    flattenerWorkList.erase(flattenerWorkList.begin());
    if (!op || isHeadOperation(op) || isTailOperation(op) ||
        isUnsupportedOp(op))
      continue;
    // While boundary refs support slice reconstruction inside the regions.
    // Their signatures retain their ranks and are not rewritten here. In
    // particular, a boundary ref does not imply that the inits are tracked.
    if (isa<scf::WhileOp>(op))
      continue;
    // Whitelist check
    bool allowed = isExplicitlyAllowedCollapseOp(op);
    // Allowed for regbase only
    allowed |= options.registerBased &&
               isa_and_present<memref::StoreOp, memref::LoadOp>(op);
    if (!allowed) {
      if (op->getNumResults() == 0)
        continue;
      const auto result = op->getResult(0);
      if (!hasCollapseGroup(result)) {
        continue;
      }
    }
    // Check if empty collapse group result
    LDBG("[Iterating collapser] " << *op);
    [[maybe_unused]] auto collapseResult = collapser(op, builder);
    assert(succeeded(collapseResult));
  }

  LLVM_DEBUG(dumpModuleOP(););
  // FLATTEN-OUT
  LLVM_DEBUG(llvm::dbgs() << "Expanding return values\n");

  for (Operation *op : outList_) {
    if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
      adjustReturnOp(returnOp, builder);
    } else if (auto reshapeOp = dyn_cast<tensor::ReshapeOp>(op)) {
      adjustTensorOutOpSource<tensor::ReshapeOp>(reshapeOp, builder);
    } else if (auto expandShapeOp = dyn_cast<tensor::ExpandShapeOp>(op)) {
      adjustTensorOutOpSrc<tensor::ExpandShapeOp>(expandShapeOp, builder);
    } else if (auto collapseShapeOp = dyn_cast<tensor::CollapseShapeOp>(op)) {
      adjustTensorOutOpSrc<tensor::CollapseShapeOp>(collapseShapeOp, builder);
    } else if (auto memrefExpand = dyn_cast<memref::ExpandShapeOp>(op)) {
      adjustMemrefOutOpSrc<memref::ExpandShapeOp>(memrefExpand, builder);
    } else if (auto memrefCollapse = dyn_cast<memref::CollapseShapeOp>(op)) {
      adjustMemrefOutOpSrc<memref::CollapseShapeOp>(memrefCollapse, builder);
    } else if (auto materializeOp =
                   dyn_cast<bufferization::MaterializeInDestinationOp>(op)) {
      // For register based, the inputs and outputs will stay collapsed
      if (!options.registerBased) {
        adjustTensorOutOpSource<bufferization::MaterializeInDestinationOp>(
            materializeOp, builder);
      }
    }
    LLVM_DEBUG(dumpModuleOP(););
  };
  for (auto *toErase : markToDelete) {
    LDBG("[Erase] " << *toErase);
    toErase->erase();
  }
  LDBG("[Finish]" << *op_);
}

void Flattener::collapseMemrefArg(Value arg, OpBuilder &builder) {
  LDBG("Collapsing Memref Arg\n");
  auto argType = cast<MemRefType>(previousType_.at(arg));
  CollapseGroup collapseGroup = getCollapseGroup(arg);

  if (utils::getShapeRank(argType).value_or(0) == 0 || collapseGroup.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "Collapse group for " << arg << " is scalar\n");
    return;
  }

  // No collapse needed
  if (collapseGroup.size() == utils::getShapeRank(argType).value_or(0)) {
    LLVM_DEBUG(llvm::dbgs()
                   << "No collapse needed because rank is the same\n";);
    return;
  }
  LLVM_DEBUG(llvm::dbgs() << "Previous type " << argType << "\n";);
  auto collapsedType =
      memref::CollapseShapeOp::computeCollapsedType(argType, collapseGroup);

  builder.setInsertionPointAfterValue(arg);

  LLVM_DEBUG(llvm::dbgs() << "Collapsing arg " << arg << "\n";);

  auto collapseOp = builder.create<memref::CollapseShapeOp>(
      arg.getLoc(), collapsedType, arg, collapseGroup);

  LLVM_DEBUG(llvm::dbgs() << "into " << collapseOp << "\n\n";);
  updatePreviousType(collapseOp.getResult(), argType);
  collapsePropagateOrVerify(collapseOp.getResult(), arg);
  LLVM_DEBUG(llvm::dbgs() << "Will replace " << arg << " with "
                          << collapseOp.getResult() << "\n";);
  newlyAddedCollapse.insert(collapseOp.getOperation());
  arg.replaceUsesWithIf(collapseOp.getResult(), [&](OpOperand &use) {
    Operation *defOp = use.getOwner();
    LLVM_DEBUG(llvm::dbgs() << "checking *defOp: " << *defOp << "\n";);
    if (defOp == collapseOp)
      return false;
    if (isa<memref::DimOp>(defOp) ||
        isa<memref::ExtractStridedMetadataOp>(defOp))
      return false;
    // If this arg is directly returned, no need to reshape
    if (isTailOperation(defOp) || isHeadOperation(defOp)) {
      LDBG("Yea here");
      return false;
    }
    return true;
  });
}

void Flattener::collapseTensorArg(Value arg, OpBuilder &builder) {
  LDBG("Collapsing Tensor Arg\n");
  auto argType = cast<RankedTensorType>(previousType_.at(arg));
  CollapseGroup collapseGroup = getCollapseGroup(arg);

  if (utils::getShapeRank(argType).value_or(0) == 0 || collapseGroup.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "Collapse group for " << arg << " is scalar\n");
    return;
  }

  // No collapse needed
  if (collapseGroup.size() == utils::getShapeRank(argType).value_or(0)) {
    LLVM_DEBUG(llvm::dbgs()
                   << "No collapse needed because rank is the same\n";);
    return;
  }
  LLVM_DEBUG(llvm::dbgs() << "Previous type " << argType << "\n";);
  auto collapsedType =
      tensor::CollapseShapeOp::inferCollapsedType(argType, collapseGroup);

  builder.setInsertionPointAfterValue(arg);

  LLVM_DEBUG(llvm::dbgs() << "Collapsing arg " << arg << "\n";);

  tensor::CollapseShapeOp collapseOp = builder.create<tensor::CollapseShapeOp>(
      arg.getLoc(), collapsedType, arg, collapseGroup);

  LLVM_DEBUG(llvm::dbgs() << "into " << collapseOp << "\n\n";);
  updatePreviousType(collapseOp.getResult(), argType);
  collapsePropagateOrVerify(collapseOp.getResult(), arg);
  LLVM_DEBUG(llvm::dbgs() << "Will replace " << arg << " with "
                          << collapseOp.getResult() << "\n";);
  arg.replaceUsesWithIf(collapseOp.getResult(), [&](OpOperand &use) {
    Operation *defOp = use.getOwner();
    if (!defOp)
      return true;
    LLVM_DEBUG(llvm::dbgs() << "checking *defOp: " << *defOp << "\n";);
    if (defOp == collapseOp)
      return false;
    if (isa<tensor::DimOp>(defOp))
      return false;
    // If this arg is directly returned, no need to reshape
    if (isTailOperation(defOp) || isHeadOperation(defOp))
      return false;
    return true;
  });
}

// Adjust block arguments
void Flattener::collapserForArg(Value arg, OpBuilder &builder) {
  LDBG("[collapserForArg] Collapsing arg here " << arg);
  if (isa<RankedTensorType>(previousType_.at(arg))) {
    collapseTensorArg(arg, builder);
    return;
  }
  collapseMemrefArg(arg, builder);
}

template <class T>
SmallVector<int64_t>
Flattener::adjustCollapseDimensions(T op, CollapseGroup indices) const {
  return adjustCollapseDimensionsArray(llvm::to_vector(op.getDimensions()),
                                       indices);
}

SmallVector<int64_t>
Flattener::adjustCollapseDimensionsArray(SmallVector<int64_t> dimensions,
                                         CollapseGroup indices) const {
  SmallVector<int64_t> newDimensions;
  int newDimPtr = 0;
  //             0          1       2    3
  // e.g: ref = [[0, 1, 2], [3, 4], [5], [6, 7, 8]]

  // if dimension is 3, 4, 5
  // it will be [1, 2]

  LLVM_DEBUG(llvm::dbgs() << "\nGetting new dimensions: ";);
  for (const auto dim : dimensions) {
    while (indices[newDimPtr].back() < dim)
      newDimPtr++;
    if (newDimensions.empty() || newDimensions.back() != newDimPtr) {
      LLVM_DEBUG(llvm::dbgs() << newDimPtr << " ";);
      newDimensions.push_back(newDimPtr);
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "\n";);
  return newDimensions;
}

void Flattener::adjustExtractOpIndices(tensor::ExtractOp extractOp,
                                       OpBuilder &builder) {
  auto extractIndices = extractOp.getIndices();
  auto src = extractOp.getTensor();
  auto collapseGroups = getCollapseGroup(src);

  SmallVector<OpFoldResult> oldMixedSize = getFlattenMixedSizes(src);
  builder.setInsertionPoint(extractOp);
  Location loc = extractOp.getLoc();
  // Define getDimSize lambda function.
  auto getDimSize = [&](int idx) -> Value {
    auto currentIntValue = getConstantIntValue(oldMixedSize[idx]);
    if (currentIntValue.has_value())
      return builder.create<arith::ConstantIndexOp>(loc,
                                                    currentIntValue.value());
    return cast<Value>(oldMixedSize[idx]);
  };

  // Compute new indices using the utility function.
  auto newIndices = computeExtractCollapsedIndices(
      collapseGroups, extractIndices, getDimSize, builder, loc);

  // Prepare the new operands.
  SmallVector<Value> extractOpNewOperands;
  extractOpNewOperands.reserve(newIndices.size() + 1);
  extractOpNewOperands.push_back(src);
  extractOpNewOperands.append(newIndices);

  updatePreviousType(extractOp.getResult());
  builder.setInsertionPoint(extractOp);
  extractOp->setOperands(extractOpNewOperands);
  LLVM_DEBUG(llvm::dbgs() << "Ok extractOp done";);
  LLVM_DEBUG(llvm::dbgs() << *extractOp->getParentOfType<func::FuncOp>(););
}

void Flattener::adjustPadOp(tensor::PadOp padOp, OpBuilder &builder) {
  auto src = padOp.getSource();
  auto collapseGroups = getCollapseGroup(src);
  auto &refPtr = dimIndices_[valueToDimIndicesIndex_.at(src)];
  auto paddedDim = padOp.getPaddedDims();
  auto staticLowPad = padOp.getStaticLow();
  auto staticHighPad = padOp.getStaticHigh();
  auto mixLowPad = padOp.getMixedLowPad();
  auto mixHighPad = padOp.getMixedHighPad();
  // sum would do, if sum wouldn't do, then collapse is invalid
  SmallVector<OpFoldResult> newMixLowPad;
  SmallVector<OpFoldResult> newMixHighPad;
  // get which one to collapse together
  LLVM_DEBUG(llvm::dbgs() << (padOp->getParentOp() ? *(padOp->getParentOp())
                                                   : *padOp););
  DenseMap<uint64_t, uint64_t> padBodyMapping;
  for (unsigned i = 0; i < collapseGroups.size(); i++) {
    int dimPushed = 0;
    for (auto idx : collapseGroups[i]) {
      padBodyMapping[idx] = i;
      if (isConnected_[refPtr[idx]].elementKind == ElementKind::HasMutation) {
        dimPushed++;
        newMixLowPad.push_back(mixLowPad[idx]);
        newMixHighPad.push_back(mixHighPad[idx]);
      }
    }
    if (dimPushed == 0) {
      dimPushed++;
      newMixLowPad.push_back(builder.getI64IntegerAttr(0));
      newMixHighPad.push_back(builder.getI64IntegerAttr(0));
    }
    assert(dimPushed == 1);
  }
  builder.setInsertionPointAfter(padOp);
  Type padType = tensor::PadOp::inferResultType(src.getType(), staticLowPad,
                                                staticHighPad);
  auto newPadOp = builder.create<tensor::PadOp>(padOp.getLoc(), padType, src,
                                                newMixLowPad, newMixHighPad);

  tensor::reshape_utils::clonePadRegion(builder, padOp, newPadOp,
                                        padBodyMapping);
  collapsePropagateOrVerify(newPadOp.getResult(), padOp.getResult());
  LLVM_DEBUG(llvm::dbgs() << "Setting pre type to "
                          << padOp.getResult().getType() << "\n";);
  updatePreviousType(newPadOp.getResult(), padOp.getResult().getType());
  replaceOpUsage(padOp, newPadOp);

  eraseOp(padOp);
  LLVM_DEBUG(llvm::dbgs() << "newPadOp parent: "
                          << (newPadOp->getParentOp()
                                  ? *(newPadOp->getParentOp())
                                  : *newPadOp)
                          << "\n";);
}

void Flattener::adjustGatherOp(hfusion::GatherOp gatherOp, OpBuilder &builder) {
  auto collapseGroups = getCollapseGroup(gatherOp.getODSOperands(0)[0]);
  auto tmpAxis = gatherOp.getAxis();
  int64_t newAxis = 0;
  for (size_t i = 0; i < collapseGroups.size(); ++i) {
    if (tmpAxis < collapseGroups[i].size()) {
      newAxis = static_cast<int64_t>(i);
      break;
    }
    tmpAxis -= collapseGroups[i].size();
  }
  builder.setInsertionPointAfter(gatherOp);
  Location loc = gatherOp.getLoc();
  Value src = gatherOp.getSrc();
  Value idx = gatherOp.getIndex();
  Value init = gatherOp.getInit();
  auto newGatherOp = builder.create<GatherOp>(loc, src, idx, init, newAxis);
  auto resVariadic = gatherOp.getResult();
  if (!resVariadic.empty()) {
    auto resType = cast<TypedValue<RankedTensorType>>(*resVariadic.begin());
    auto newResType =
        cast<TypedValue<RankedTensorType>>(*newGatherOp.getResult().begin());
    collapsePropagateOrVerify(newResType, resType);
    updatePreviousType(newResType, resType.getType());
  }
  replaceOpUsage(gatherOp, newGatherOp);
  eraseOp(gatherOp);
}

void Flattener::adjustGatherLoadOp(hfusion::GatherLoadOp gatherLoadOp,
                                   OpBuilder &builder) {
  Value ref = gatherLoadOp.getDst();
  if (!hasCollapseGroup(ref) && gatherLoadOp.getResult()) {
    ref = gatherLoadOp.getResult();
  }
  if (!hasCollapseGroup(ref)) {
    adjustResultType(gatherLoadOp);
    return;
  }

  // Gather-load has no explicit axis attribute, so the collapsed
  // destination/result shape becomes the canonical iteration space for every
  // tensor operand that participates in the access.
  auto collapseGroup = getCollapseGroup(ref);
  auto collapseTensorOperand = [&](Value operand) -> Value {
    auto tensorType = dyn_cast<RankedTensorType>(operand.getType());
    if (!tensorType || collapseGroup.empty() ||
        collapseGroup.size() == static_cast<size_t>(tensorType.getRank())) {
      return operand;
    }
    auto collapsedType =
        tensor::CollapseShapeOp::inferCollapsedType(tensorType, collapseGroup);
    auto collapseOp = builder.create<tensor::CollapseShapeOp>(
        operand.getLoc(), collapsedType, operand, collapseGroup);
    updatePreviousType(collapseOp.getResult(), tensorType);
    collapsePropagateOrVerify(collapseOp.getResult(), operand);
    return collapseOp.getResult();
  };

  builder.setInsertionPoint(gatherLoadOp);
  Value indices = collapseTensorOperand(gatherLoadOp.getIndices());
  Value mask = gatherLoadOp.getMask()
                   ? collapseTensorOperand(gatherLoadOp.getMask())
                   : Value();
  Value other = gatherLoadOp.getOther()
                    ? collapseTensorOperand(gatherLoadOp.getOther())
                    : Value();
  Value dst = collapseTensorOperand(gatherLoadOp.getDst());

  builder.setInsertionPointAfter(gatherLoadOp);
  auto newGatherLoadOp = builder.create<hfusion::GatherLoadOp>(
      gatherLoadOp.getLoc(), gatherLoadOp.getBase(), indices,
      gatherLoadOp.getBurstLen(), mask, other, dst, gatherLoadOp.getCacheAttr(),
      gatherLoadOp.getEvictAttr(), gatherLoadOp.getIsVolatileAttr());
  if (gatherLoadOp.getResult()) {
    auto oldRes = gatherLoadOp.getResult();
    auto newRes = newGatherLoadOp.getResult();
    collapsePropagateOrVerify(newRes, oldRes);
    updatePreviousType(newRes, oldRes.getType());
  }
  replaceOpUsage(gatherLoadOp, newGatherLoadOp);
  eraseOp(gatherLoadOp);
}

void Flattener::adjustScatterStoreOp(hfusion::ScatterStoreOp scatterStoreOp,
                                     OpBuilder &builder) {
  Value accessRef = scatterStoreOp.getIndices();
  if (!hasCollapseGroup(accessRef) &&
      hasCollapseGroup(scatterStoreOp.getData())) {
    accessRef = scatterStoreOp.getData();
  }
  if (!hasCollapseGroup(accessRef) && scatterStoreOp.getMask() &&
      hasCollapseGroup(scatterStoreOp.getMask())) {
    accessRef = scatterStoreOp.getMask();
  }

  Value dstRef = scatterStoreOp.getBase();
  if (!hasCollapseGroup(dstRef) && scatterStoreOp.getResult()) {
    dstRef = scatterStoreOp.getResult();
  }

  if (!hasCollapseGroup(accessRef) && !hasCollapseGroup(dstRef)) {
    adjustResultType(scatterStoreOp);
    return;
  }

  CollapseGroup accessCollapseGroup;
  if (hasCollapseGroup(accessRef)) {
    accessCollapseGroup = getCollapseGroup(accessRef);
  }
  CollapseGroup dstCollapseGroup;
  if (hasCollapseGroup(dstRef)) {
    dstCollapseGroup = getCollapseGroup(dstRef);
  }

  auto collapseTensorOperand =
      [&](Value operand, const CollapseGroup &collapseGroup) -> Value {
    auto tensorType = dyn_cast<RankedTensorType>(operand.getType());
    if (!tensorType || collapseGroup.empty() ||
        collapseGroup.size() == static_cast<size_t>(tensorType.getRank())) {
      return operand;
    }
    auto collapsedType =
        tensor::CollapseShapeOp::inferCollapsedType(tensorType, collapseGroup);
    auto collapseOp = builder.create<tensor::CollapseShapeOp>(
        operand.getLoc(), collapsedType, operand, collapseGroup);
    updatePreviousType(collapseOp.getResult(), tensorType);
    collapsePropagateOrVerify(collapseOp.getResult(), operand);
    return collapseOp.getResult();
  };

  builder.setInsertionPoint(scatterStoreOp);
  Value indices =
      collapseTensorOperand(scatterStoreOp.getIndices(), accessCollapseGroup);
  Value data =
      collapseTensorOperand(scatterStoreOp.getData(), accessCollapseGroup);
  Value mask =
      scatterStoreOp.getMask()
          ? collapseTensorOperand(scatterStoreOp.getMask(), accessCollapseGroup)
          : Value();
  Value base =
      collapseTensorOperand(scatterStoreOp.getBase(), dstCollapseGroup);

  builder.setInsertionPointAfter(scatterStoreOp);
  SmallVector<Type> resultTypes;
  if (scatterStoreOp.getResult()) {
    resultTypes.push_back(base.getType());
  }
  auto newScatterStoreOp = builder.create<hfusion::ScatterStoreOp>(
      scatterStoreOp.getLoc(), resultTypes, indices, data,
      scatterStoreOp.getBurstLen(), mask, base, scatterStoreOp.getCacheAttr(),
      scatterStoreOp.getEvictAttr());
  if (scatterStoreOp.getResult()) {
    auto oldRes = scatterStoreOp.getResult();
    auto newRes = newScatterStoreOp.getResult();
    collapsePropagateOrVerify(newRes, oldRes);
    updatePreviousType(newRes, oldRes.getType());
  }
  replaceOpUsage(scatterStoreOp, newScatterStoreOp);
  eraseOp(scatterStoreOp);
}

void Flattener::adjustConcatOp(tensor::ConcatOp concatOp) {
  auto collapseGroups = getCollapseGroup(concatOp.getInputs()[0]);
  auto tmpDim = concatOp.getDim();
  int64_t newDim = 0;
  for (size_t i = 0; i < collapseGroups.size(); ++i) {
    if (tmpDim < collapseGroups[i].size()) {
      newDim = static_cast<int64_t>(i);
      break;
    }
    tmpDim -= collapseGroups[i].size();
  }
  concatOp.setDim(newDim);
  updatePreviousType(concatOp.getResult());
  auto resType = concatOp.inferResultType(newDim, concatOp->getOperandTypes());
  concatOp.getResult().setType(resType);
}

void Flattener::adjustInterleaveOp(hfusion::InterleaveOp interleaveOp) {
  updatePreviousType(interleaveOp.getResult());
  auto input0Type = interleaveOp.getInput()[0].getType();
  auto staticShape = utils::getShape(input0Type);
  if (!ShapedType::isDynamic(staticShape.back())) {
    staticShape.back() *= interleaveOp.getInterLeaveChannelNums();
  }
  interleaveOp.getResult().setType(
      RankedTensorType::get(staticShape, getElementTypeOrSelf(input0Type)));
}

void Flattener::adjustDeinterleaveOp(hfusion::DeinterleaveOp deinterleaveOp) {
  auto inputType = deinterleaveOp.getInput().getType();
  auto staticShape = utils::getShape(inputType);
  if (!ShapedType::isDynamic(staticShape.back())) {
    staticShape.back() /= deinterleaveOp.getDeInterLeaveChannelNum();
  }
  for (auto res : deinterleaveOp->getResults()) {
    updatePreviousType(res);
    res.setType(
        RankedTensorType::get(staticShape, getElementTypeOrSelf(inputType)));
  }
}

LogicalResult Flattener::VerifyCollapsedOperand(Operation *op) const {
  for (Value operand : op->getOperands()) {
    if (isa<TensorType>(operand.getType()) &&
        !valueToDimIndicesIndex_.contains(operand)) {
      if (utils::getShapeRank(operand).value_or(0) == 0) {
        continue;
      }
      llvm::errs() << "Error: Not all operands are collapsed for op: " << *op
                   << "\n";
      llvm::errs() << operand << "\n";
      return failure();
    }
  }
  return success();
}

void Flattener::adjustResultTypeFromOperand(Operation *op) {
  for (unsigned i = 0; i < op->getNumResults(); ++i) {
    auto currentRes = op->getResult(i);
    // assign for collapsed
    updatePreviousType(currentRes);
    currentRes.setType(op->getOperands().front().getType());
  }
}

void Flattener::adjustResultType(DestinationStyleOpInterface dpsLikeOp) {
  for (unsigned i = 0; i < dpsLikeOp->getNumResults(); ++i) {
    // Get the collapsed type from the corresponding init operand
    auto collapsedType = dpsLikeOp.getDpsInitOperand(i)->get().getType();

    // Modify the existing operation's result type
    auto currentRes = dpsLikeOp->getResult(i);
    // assign for collapsed
    updatePreviousType(currentRes);
    currentRes.setType(collapsedType);
  }
}

void Flattener::adjustSelectOp(Operation *op, OpBuilder &builder) {
  Value result = op->getResult(0);
  if (!hasCollapseGroup(result) || !previousType_.contains(result))
    return;
  auto origType = dyn_cast<RankedTensorType>(previousType_.at(result));
  if (!origType)
    return;

  RankedTensorType newResultType = origType;
  CollapseGroup group = getCollapseGroup(result);
  if (static_cast<int64_t>(group.size()) < origType.getRank()) {
    SmallVector<int64_t> newShape;
    for (const ReassociationIndices &indices : group) {
      int64_t product = 1;
      bool isDynamic = false;
      for (int64_t idx : indices) {
        int64_t dim = origType.getDimSize(idx);
        if (ShapedType::isDynamic(dim)) {
          isDynamic = true;
          break;
        }
        product *= dim;
      }
      newShape.push_back(isDynamic ? ShapedType::kDynamic : product);
    }
    newResultType = RankedTensorType::get(newShape, origType.getElementType(),
                                          origType.getEncoding());
  }

  builder.setInsertionPoint(op);
  SmallVector<Value> newOperands;
  bool changed = newResultType != result.getType();
  auto selectOp = cast<arith::SelectOp>(op);
  for (unsigned i = 0; i < op->getNumOperands(); ++i) {
    Value operand = op->getOperand(i);
    auto operandType = dyn_cast<RankedTensorType>(operand.getType());
    if (!operandType) {
      newOperands.push_back(operand);
      continue;
    }

    RankedTensorType targetType = newResultType;
    if (operand == selectOp.getCondition())
      targetType = RankedTensorType::get(newResultType.getShape(),
                                         operandType.getElementType(),
                                         operandType.getEncoding());
    if (operandType == targetType) {
      newOperands.push_back(operand);
      continue;
    }
    auto reassoc = getReassociationIndicesForReshape(operandType, targetType);
    if (!reassoc) {
      newOperands.push_back(operand);
      continue;
    }
    changed = true;
    if (targetType.getRank() > operandType.getRank()) {
      auto expandOp = builder.create<tensor::ExpandShapeOp>(
          op->getLoc(), targetType, operand, *reassoc);
      newOperands.push_back(expandOp.getResult());
    } else {
      auto collapseOp = builder.create<tensor::CollapseShapeOp>(
          op->getLoc(), targetType, operand, *reassoc);
      newOperands.push_back(collapseOp.getResult());
    }
  }
  if (!changed)
    return;
  updatePreviousType(result);
  result.setType(newResultType);
  op->setOperands(newOperands);
}

void Flattener::adjustBroadcastOp(linalg::BroadcastOp broadcastOp,
                                  OpBuilder &builder) {
  auto newDimensions = adjustCollapseDimensions(
      broadcastOp, getCollapseGroup(broadcastOp->getResult(0)));
  broadcastOp.setDimensionsAttr(builder.getDenseI64ArrayAttr(newDimensions));
}

void Flattener::adjustTransposeOp(linalg::TransposeOp transposeOp,
                                  OpBuilder &builder) const {
  LLVM_DEBUG(llvm::dbgs() << "Adjusting transpose \n";);
  auto oldPerm = transposeOp.getPermutation();
  auto mapping = utils::getReassociationMapping(
      getCollapseGroup(transposeOp->getResult(0)));
  auto newPerm = utils::getNewIndexingFullPermutation(oldPerm, mapping);
  transposeOp.setPermutationAttr(builder.getDenseI64ArrayAttr(newPerm));
}

template <class T> void Flattener::adjustReduceLikeOpBody(T reduceOp) const {
  auto collapseGroup = getCollapseGroup(reduceOp.getDpsInputs()[0]);
  auto newDimensions = adjustCollapseDimensions(reduceOp, collapseGroup);
  reduceOp.setDimensionsAttr(
      DenseI64ArrayAttr::get(reduceOp.getContext(), newDimensions));
  DenseMap<uint64_t, uint64_t> targetLinalgIndex;
  for (size_t i = 0; i < collapseGroup.size(); ++i) {
    for (auto idx : collapseGroup[i]) {
      targetLinalgIndex[idx] = i;
      LDBG(idx << " " << i);
    }
  }
  reduceOp.walk([&](linalg::IndexOp indexOp) {
    const auto accessedIdx = indexOp.getDim();
    indexOp.setDim(targetLinalgIndex[accessedIdx]);
  });
}

template <class T> void Flattener::adjustCumOp(T cumOp, OpBuilder &builder) {
  auto collapseGroups = getCollapseGroup(cumOp.getODSOperands(0)[0]);
  int64_t tmpCumDim = cumOp.getCumDims()[0];
  int64_t newCumDim = 0;

  // Given group reassociation, find the new cumulative dimension by tracking
  // the collapsed groups
  // For example
  //  0    1          2    3
  // [[A], [B, C, D], [E], [F, G]]
  // if the old dimension is 4
  // then the new Dimension is 2
  // Take a look at adjustCollapseDimensions in the future if cumDim is more
  // than 1
  for (size_t i = 0; i < collapseGroups.size(); ++i) {
    auto groupSize = static_cast<int64_t>(collapseGroups[i].size());
    if (tmpCumDim < groupSize) {
      newCumDim = static_cast<int64_t>(i);
      break;
    }
    tmpCumDim -= groupSize;
  }

  // change new cum dims
  llvm::SmallVector<int64_t> newCumDims = {newCumDim};
  cumOp.setCumDims(newCumDims);

  // Preserve output element type (cumsum may promote i32 → i64) while
  // flattening the output shape to the input's collapsed shape.
  auto inputTy = cast<ShapedType>(cumOp.getInput().getType());
  auto res = cumOp.getResult();
  auto outTy = cast<ShapedType>(res.getType());
  RankedTensorType newOutTy =
      RankedTensorType::get(inputTy.getShape(), outTy.getElementType());
  updatePreviousType(res);
  res.setType(newOutTy);
}

std::optional<SmallVector<int64_t>>
Flattener::getConstantStrides(MemRefType memrefType) {
  SmallVector<int64_t> strides;
  int64_t offset;
  LogicalResult hasStaticInformation =
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      getStridesAndOffset(memrefType, strides, offset);
#else
      memrefType.getStridesAndOffset(strides, offset);
#endif
  if (failed(hasStaticInformation)) {
    return std::nullopt;
  }
  return strides;
}

template <class T>
void Flattener::calculateOffsets(T slicingOp,
                                 ReassociationIndices &collapseGroup,
                                 SmallVector<OpFoldResult> &newMixedOffsets,
                                 OpBuilder &builder) {
  ShapedType srcMemRefType;
  Value srcValue;
  if (std::is_same_v<T, tensor::InsertSliceOp>) {
    srcMemRefType = dyn_cast<ShapedType>(slicingOp.getResult().getType());
    srcValue = slicingOp.getResult();
  } else {
    srcMemRefType = dyn_cast<ShapedType>(previousType_[slicingOp.getSource()]);
    srcValue = slicingOp.getSource();
  }
  if (!srcMemRefType)
    llvm::report_fatal_error("srcMemRefType is NULL");
  ArrayRef<int64_t> srcShape = srcMemRefType.getShape();
  auto loc = slicingOp.getLoc();
  int64_t groupSize = (int64_t)collapseGroup.size();
  auto mixedOffsets = slicingOp.getMixedOffsets();
  SmallVector<int64_t> cumSize(groupSize);
  int curSize = 1;
  for (int64_t i = groupSize - 1; i >= 0; --i) {
    auto idx = collapseGroup[i];
    cumSize[i] = curSize;
    curSize *= srcShape[idx];
  }

  SmallVector<bool> cumSizeDynamic(groupSize, false);
  bool suffixHasDynamic = false;
  for (int64_t i = groupSize - 1; i >= 0; --i) {
    cumSizeDynamic[i] = suffixHasDynamic;
    if (ShapedType::isDynamic(srcShape[collapseGroup[i]]))
      suffixHasDynamic = true;
  }

  int64_t realVal = 0;
  bool isStatic = true;
  for (int64_t i = 0; i < groupSize; ++i) {
    auto idx = collapseGroup[i];
    OpFoldResult ofr = mixedOffsets[idx];
    if (isa<Value>(ofr)) {
      isStatic = false;
      continue;
    }
    if (isa<Attribute>(ofr)) {
      auto offsetInt = getConstantIntValue(ofr);
      if (!offsetInt.has_value())
        continue;
      if (cumSizeDynamic[i]) {
        if (offsetInt.value() != 0)
          isStatic = false;
        continue;
      }
      realVal += offsetInt.value() * cumSize[i];
    }
  }
  if (!isStatic) {
    builder.setInsertionPoint(slicingOp);
    Value adder = builder.create<arith::ConstantIndexOp>(loc, realVal);

    auto flattenMixedSizes = getFlattenMixedSizes(srcValue);
    SmallVector<Value> runtimeCumSize(groupSize, Value());
    auto getRuntimeCumSize = [&](int64_t i) -> Value {
      if (runtimeCumSize[i])
        return runtimeCumSize[i];
      Value acc = builder.create<arith::ConstantIndexOp>(loc, 1);
      for (int64_t j = i + 1; j < groupSize; ++j) {
        int64_t dimIdx = collapseGroup[j];
        OpFoldResult sizeOfr = flattenMixedSizes[dimIdx];
        Value dimVal;
        if (auto constSize = getConstantIntValue(sizeOfr))
          dimVal =
              builder.create<arith::ConstantIndexOp>(loc, constSize.value());
        else
          dimVal = cast<Value>(sizeOfr);
        acc = builder.create<arith::MulIOp>(loc, acc, dimVal);
      }
      runtimeCumSize[i] = acc;
      return acc;
    };
    for (int64_t i = 0; i < groupSize; ++i) {
      auto idx = collapseGroup[i];
      if (mixedOffsets[idx].template is<Value>()) {
        auto val = mixedOffsets[idx].template get<Value>();
        Value multiplier =
            cumSizeDynamic[i]
                ? getRuntimeCumSize(i)
                : builder.create<arith::ConstantIndexOp>(loc, cumSize[i]);
        Value product = builder.create<arith::MulIOp>(loc, val, multiplier);
        adder = builder.create<arith::AddIOp>(loc, adder, product);
      } else if (cumSizeDynamic[i]) {
        auto offsetInt = getConstantIntValue(mixedOffsets[idx]);
        if (!offsetInt.has_value())
          continue;
        if (offsetInt.value() == 0)
          continue;
        Value constOffset =
            builder.create<arith::ConstantIndexOp>(loc, offsetInt.value());
        Value product = builder.create<arith::MulIOp>(loc, constOffset,
                                                      getRuntimeCumSize(i));
        adder = builder.create<arith::AddIOp>(loc, adder, product);
      }
    }
    newMixedOffsets.push_back(adder);
  } else {
    newMixedOffsets.push_back(builder.getI64IntegerAttr(realVal));
  }
}

void Flattener::calculateSubviewStrides(
    memref::SubViewOp slicingOp, ReassociationIndices &collapseGroup,
    SmallVector<OpFoldResult> &newMixedStrides, OpBuilder &builder) {

  auto src = slicingOp.getSource();
  auto res = slicingOp.getResult();
  auto resMemRefType = res.getType();
  auto srcMemRefType = dyn_cast<MemRefType>(previousType_[src]);
  LDBG("srcMemRefType " << srcMemRefType);
  auto mixedSizes = slicingOp.getMixedSizes();
  auto mixedStrides = slicingOp.getMixedStrides();
  auto srcStride = Flattener::getConstantStrides(srcMemRefType);
  if (!srcStride.has_value())
    llvm::report_fatal_error("srcStride is expected to have a value here");
  const auto &droppedDims = sliceDroppedDims_.at(slicingOp.getOperation());
  bool rankReduced = droppedDims.any();
  bool allUnit = llvm::all_of(collapseGroup, [&](int64_t axis) {
    return getConstantIntValue(mixedSizes[axis]) == 1;
  });
  int64_t firstRetainedUnit = -1;
  if (rankReduced && allUnit) {
    auto retained = llvm::find_if(
        collapseGroup, [&](int64_t axis) { return !droppedDims[axis]; });
    if (retained != collapseGroup.end())
      firstRetainedUnit = *retained;
  }
  auto contiguousMask =
      mlir::hivm::detail::getContiguousAxesImpl({resMemRefType});
  bool isContinuous = true;
  int64_t lastGroupIdx = (int64_t)collapseGroup.size() - 1;

  ArrayRef<int64_t> srcShape = srcMemRefType.getShape();
  int64_t groupSize = (int64_t)collapseGroup.size();
  SmallVector<int64_t> cumSize(groupSize);
  int64_t curSize = 1;
  for (int64_t j = groupSize - 1; j >= 0; --j) {
    cumSize[j] = curSize;
    int64_t extent = srcShape[collapseGroup[j]];
    curSize = ShapedType::isDynamic(curSize) || ShapedType::isDynamic(extent)
                  ? ShapedType::kDynamic
                  : curSize * extent;
  }

  // Traverse collapseGroup from back to front.
  for (int64_t i = lastGroupIdx; i >= 0; --i) {
    auto idx = collapseGroup[i];
    auto sizeInt = getConstantIntValue(mixedSizes[idx]);
    auto strideInt = getConstantIntValue(mixedStrides[idx]);

    // CollapseShapeOp skips trailing unit axes down to the first result
    // axis in an all-unit group. Map that axis back to its source pivot.
    if (sizeInt == 1 && i != 0 && idx != firstRetainedUnit) {
      if (!rankReduced && !contiguousMask[idx]) {
        isContinuous = false;
      }
      continue;
    }
    if (!strideInt.has_value() || ShapedType::isDynamic(cumSize[i]) ||
        ShapedType::isDynamic(srcStride.value()[idx])) {
      if (i != lastGroupIdx) {
        SmallVector<OpFoldResult> flattenMixedSizes = getFlattenMixedSizes(src);
        if (flattenMixedSizes.size() != mixedStrides.size() &&
            llvm::none_of(srcShape, [](int64_t size) {
              return ShapedType::isDynamic(size);
            })) {
          flattenMixedSizes = llvm::map_to_vector(srcShape, [&](int64_t size) {
            return OpFoldResult(builder.getIndexAttr(size));
          });
        }
        if (flattenMixedSizes.size() != mixedStrides.size())
          llvm::report_fatal_error(
              "original source extents unavailable for subview stride scaling");
        if (flattenMixedSizes.size() == mixedStrides.size()) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(slicingOp);
          Value acc;
          if (auto constStride = getConstantIntValue(mixedStrides[idx]))
            acc = builder.create<arith::ConstantIndexOp>(slicingOp.getLoc(),
                                                         constStride.value());
          else
            acc = cast<Value>(mixedStrides[idx]);
          for (int64_t j = i + 1; j < groupSize; ++j) {
            int64_t dimIdx = collapseGroup[j];
            OpFoldResult sizeOfr = flattenMixedSizes[dimIdx];
            if (auto constSize = getConstantIntValue(sizeOfr)) {
              acc = builder.create<arith::MulIOp>(
                  slicingOp.getLoc(), acc,
                  builder.create<arith::ConstantIndexOp>(slicingOp.getLoc(),
                                                         constSize.value()));
            } else {
              acc = builder.create<arith::MulIOp>(slicingOp.getLoc(), acc,
                                                  cast<Value>(sizeOfr));
            }
          }
          newMixedStrides.push_back(acc);
          return;
        }
      }
      newMixedStrides.push_back(mixedStrides[idx]);
      return;
    }

    // Non-contiguous dim merging: use cumSize within the group rather than
    // the full srcStride, because after collapsing, the stride of the
    // collapsed dim only covers dims inside this group.
    if (rankReduced || (i != lastGroupIdx && !isContinuous)) {
      newMixedStrides.push_back(
          builder.getI64IntegerAttr(strideInt.value() * cumSize[i]));
      return;
    }

    // Contiguous dim merging, add the mixedStrides trailing-axis parameter.
    auto trailingStride =
        getConstantIntValue(mixedStrides[collapseGroup[lastGroupIdx]]);
    newMixedStrides.push_back(
        builder.getI64IntegerAttr(trailingStride.value()));
    return;
  }
}

template <class T, typename>
void Flattener::calculateSliceStrides(
    T sliceOp, ReassociationIndices &collapseGroup,
    SmallVector<OpFoldResult> &newMixedStrides, OpBuilder &builder) {
  // We could not combine sliceOp with subviewOp currently,
  // please read this before trying combining.
  // FlattenOps process subviewOp & sliceOp differently,
  // axis continuity is processed during processBFS in
  // processSlicingOp for sliceOp, but during adjusting in
  // calculateSubviewStrides of subviewOp
  assert(!collapseGroup.empty() && "collapse group must not be empty");

  Value src = sliceOp.getSource();
  if (std::is_same_v<T, tensor::InsertSliceOp>)
    src = sliceOp.getResult();
  [[maybe_unused]] auto previousTy =
      dyn_cast<RankedTensorType>(previousType_[src]);
  assert(previousTy &&
         "extract_slice source must have previous ranked tensor type");

  auto mixedSizes = sliceOp.getMixedSizes();
  auto mixedStrides = sliceOp.getMixedStrides();
  assert(previousTy.getRank() == static_cast<int64_t>(mixedSizes.size()) &&
         "extract_slice rank must match source rank");
  // Find the last non-unit pos in the collapse group.
  int64_t pivotPos = static_cast<int64_t>(collapseGroup.size()) - 1;
  while (pivotPos > 0) {
    int64_t axis = collapseGroup[pivotPos];
    auto maybeSize = getConstantIntValue(mixedSizes[axis]);
    if (!maybeSize.has_value() || maybeSize.value() != 1)
      break;
    --pivotPos;
  }

  // If there is no trailing unit dim, keep the stride of the last
  // non-unit extract axis.
  int64_t pivotAxis = collapseGroup[pivotPos];
  OpFoldResult collapsedStride = mixedStrides[pivotAxis];
  if (pivotPos == static_cast<int64_t>(collapseGroup.size()) - 1) {
    newMixedStrides.push_back(collapsedStride);
    return;
  }

  // For trailing unit dims absorbed into the collapse group, preserve the
  // pivot slice stride multiplied by the trailing source extents. Example:
  // <a x b x c> -> <a x b x 1> with [[0], [1, 2]] collapses to <a x b>,
  // and the final stride should stay c rather than 1.
  auto previousMixedSizes = getFlattenMixedSizes(src);
  assert(previousMixedSizes.size() == mixedSizes.size() &&
         "previous mixed sizes must match original extract rank");
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(sliceOp);
  OpFoldResult stride = collapsedStride;
  for (int64_t i = pivotPos + 1; i < static_cast<int64_t>(collapseGroup.size());
       ++i) {
    OpFoldResult extent = previousMixedSizes[collapseGroup[i]];
    auto staticStride = getConstantIntValue(stride);
    auto staticExtent = getConstantIntValue(extent);
    if (staticStride && staticExtent) {
      stride = builder.getI64IntegerAttr(*staticStride * *staticExtent);
    } else {
      Value strideValue =
          getValueOrCreateConstantIndexOp(builder, sliceOp.getLoc(), stride);
      Value extentValue =
          getValueOrCreateConstantIndexOp(builder, sliceOp.getLoc(), extent);
      stride =
          builder
              .create<arith::MulIOp>(sliceOp.getLoc(), strideValue, extentValue)
              .getResult();
    }
  }
  newMixedStrides.push_back(stride);
}

template <class T>
void Flattener::computeNewSlicingOperands(
    T slicingOp, SmallVector<OpFoldResult> &newMixedOffsets,
    SmallVector<OpFoldResult> &newMixedSizes,
    SmallVector<OpFoldResult> &newMixedStrides, OpBuilder &builder) {
  OpBuilder::InsertionGuard guard(builder);
  Value src;
  if (std::is_same_v<T, tensor::InsertSliceOp>) {
    src = slicingOp.getResult();
  } else {
    src = slicingOp.getSource();
  }
  auto refPtr = getValueDimIndices(src);
  auto collapseGroups = getCollapseGroup(src);
  auto loc = slicingOp.getLoc();
  auto mixedOffsets = slicingOp.getMixedOffsets();
  auto mixedSizes = slicingOp.getMixedSizes();
  auto mixedStrides = slicingOp.getMixedStrides();
  for (auto &collapseGroup : collapseGroups) {
    LDBG("Computing collapse: " << to_string(collapseGroup));
    int dimPushed = 0;
    for (auto idx : collapseGroup) {
      if (isConnected_[refPtr[idx]].elementKind == ElementKind::HasMutation) {
        dimPushed++;
        newMixedOffsets.push_back(mixedOffsets[idx]);
        newMixedSizes.push_back(mixedSizes[idx]);
        newMixedStrides.push_back(mixedStrides[idx]);
      }
    }
    if (dimPushed == 0) {
      dimPushed++;
      if (auto subview = dyn_cast<memref::SubViewOp>(*slicingOp)) {
        calculateSubviewStrides(subview, collapseGroup, newMixedStrides,
                                builder);
      } else if (auto extractSliceOp =
                     dyn_cast<tensor::ExtractSliceOp>(*slicingOp)) {
        calculateSliceStrides(extractSliceOp, collapseGroup, newMixedStrides,
                              builder);
      } else if (auto insertSliceOp =
                     dyn_cast<tensor::InsertSliceOp>(*slicingOp)) {
        calculateSliceStrides(insertSliceOp, collapseGroup, newMixedStrides,
                              builder);
      } else {
        auto realStridedValue =
            getConstantIntValue(mixedStrides[collapseGroup.back()]);
        assert(realStridedValue.has_value());
        auto realStrided = realStridedValue.value();
        newMixedStrides.push_back(builder.getI64IntegerAttr(realStrided));
      }
      calculateOffsets(slicingOp, collapseGroup, newMixedOffsets, builder);
      builder.setInsertionPointAfter(slicingOp);

      // Multiply all the extract slice here, dynamic support
      int64_t realVal = 1;
      bool isStatic = true;
      for (auto idx : collapseGroup) {
        OpFoldResult ofr = mixedSizes[idx];
        if (isa<Value>(ofr)) {
          isStatic = false;
          continue;
        }
        if (isa<Attribute>(ofr)) {
          auto sizeInt = getConstantIntValue(ofr);
          if (!sizeInt.has_value())
            continue;
          realVal *= sizeInt.value();
        }
      }
      if (!isStatic) {
        builder.setInsertionPointToStart(slicingOp.getOperation()->getBlock());
        Value multiplier = builder.create<arith::ConstantIndexOp>(loc, realVal);
        SmallVector<Value> valueMixed;
        for (auto idx : collapseGroup) {
          if (mixedSizes[idx].template is<Value>()) {
            valueMixed.push_back(mixedSizes[idx].template get<Value>());
            // To avoid this kind of dependency issue:
            // %accumulator
            // %value2 = ...
            // %mult2 = mult %mult1, % value2
            // %value1 = ...
            // %mult1 = mult %accumulator, %value1
          }
        }
        std::sort(valueMixed.begin(), valueMixed.end(),
                  [](const Value &valueA, const Value &valueB) -> bool {
                    if (isa<BlockArgument>(valueB))
                      return false;
                    if (isa<BlockArgument>(valueA))
                      return true;
                    return (valueA.getDefiningOp()->isBeforeInBlock(
                        valueB.getDefiningOp()));
                  });
        for (auto val : valueMixed) {
          builder.setInsertionPoint(slicingOp);
          multiplier = builder.create<arith::MulIOp>(loc, multiplier, val);
        }
        newMixedSizes.push_back(multiplier);
      } else {
        newMixedSizes.push_back(builder.getI64IntegerAttr(realVal));
      }
    }
    assert(dimPushed == 1);
  }
}

void Flattener::adjustExtractSliceOp(tensor::ExtractSliceOp extractSliceOp,
                                     mlir::OpBuilder &builder) {
  SmallVector<OpFoldResult> newMixedOffsets;
  SmallVector<OpFoldResult> newMixedSizes;
  SmallVector<OpFoldResult> newMixedStrides;
  computeNewSlicingOperands(extractSliceOp, newMixedOffsets, newMixedSizes,
                            newMixedStrides, builder);
  auto collapseGroups = getCollapseGroup(extractSliceOp.getResult());
  auto oldResultType =
      llvm::cast<RankedTensorType>(extractSliceOp.getResult().getType());
  // A rank-reducing slice can keep its result rank when its source flattens.
  // Reuse its declared type in that case to preserve the tensor encoding
  // that inferCollapsedType would drop.
  RankedTensorType resultType = oldResultType;
  if (!collapseGroups.empty() &&
      collapseGroups.size() != oldResultType.getShape().size()) {
    resultType = tensor::CollapseShapeOp::inferCollapsedType(oldResultType,
                                                             collapseGroups);
  }
  // get which one to collapse together
  builder.setInsertionPoint(extractSliceOp);
  auto newExtractSliceOp = builder.create<tensor::ExtractSliceOp>(
      extractSliceOp.getLoc(), resultType, extractSliceOp.getSource(),
      newMixedOffsets, newMixedSizes, newMixedStrides);
  collapsePropagateOrVerify(newExtractSliceOp.getResult(),
                            extractSliceOp.getResult());
  updatePreviousType(newExtractSliceOp.getResult(),
                     extractSliceOp.getResult().getType());
  replaceOpUsage(extractSliceOp, newExtractSliceOp);
  eraseOp(extractSliceOp);
}

void Flattener::adjustInsertOpIndices(tensor::InsertOp insertOp,
                                      mlir::OpBuilder &builder) {
  auto insertIndices = insertOp.getIndices();
  auto dest = insertOp.getDest();
  auto collapseGroups = getCollapseGroup(dest);

  SmallVector<OpFoldResult> oldMixedSize = getFlattenMixedSizes(dest);
  builder.setInsertionPoint(insertOp);
  Location loc = insertOp.getLoc();
  // Define getDimSize lambda function.
  auto getDimSize = [&](int idx) -> Value {
    return getValueOrCreateConstantIndexOp(builder, loc, oldMixedSize[idx]);
  };
  // Compute new indices using the utility function.
  auto newIndices = computeExtractCollapsedIndices(
      collapseGroups, insertIndices, getDimSize, builder, loc);
  // Prepare the new operands.
  SmallVector<Value> insertOpNewOperands;
  insertOpNewOperands.reserve(newIndices.size() + 2);
  insertOpNewOperands.push_back(insertOp.getScalar());
  insertOpNewOperands.push_back(dest);
  insertOpNewOperands.append(newIndices);
  updatePreviousType(insertOp.getResult());
  builder.setInsertionPoint(insertOp);
  insertOp->setOperands(insertOpNewOperands);
  insertOp.getResult().setType(dest.getType());
  LLVM_DEBUG(llvm::dbgs() << "Ok insertOp done";);
  LLVM_DEBUG(llvm::dbgs() << *insertOp->getParentOfType<func::FuncOp>(););
}

void Flattener::adjustInsertSliceOp(tensor::InsertSliceOp insertSliceOp,
                                    mlir::OpBuilder &builder) {
  SmallVector<OpFoldResult> newMixedOffsets;
  SmallVector<OpFoldResult> newMixedSizes;
  SmallVector<OpFoldResult> newMixedStrides;
  computeNewSlicingOperands(insertSliceOp, newMixedOffsets, newMixedSizes,
                            newMixedStrides, builder);
  builder.setInsertionPoint(insertSliceOp);
  auto newInsertSliceOp = builder.create<tensor::InsertSliceOp>(
      insertSliceOp.getLoc(), insertSliceOp.getSource(),
      insertSliceOp.getDest(), newMixedOffsets, newMixedSizes, newMixedStrides);

  collapsePropagateOrVerify(newInsertSliceOp.getResult(),
                            insertSliceOp.getResult());
  updatePreviousType(newInsertSliceOp.getResult(),
                     insertSliceOp.getResult().getType());
  replaceOpUsage(insertSliceOp, newInsertSliceOp);
  eraseOp(insertSliceOp);
}

MemRefType Flattener::inferResultMemRefType(memref::SubViewOp subviewOp) {
  auto res = subviewOp.getResult();
  auto resMemRefType = dyn_cast<MemRefType>(res.getType());
  auto collapseGroups = getCollapseGroup(res);
  // With one group per result dimension, recomputing the subview type can
  // turn an affine layout into an equivalent strided layout. Keep the
  // original attribute so scope.return still matches the scope result type.
  if (collapseGroups.size() == resMemRefType.getShape().size())
    return resMemRefType;
  auto collapsedType = memref::CollapseShapeOp::computeCollapsedType(
      resMemRefType, collapseGroups);
  return collapsedType;
}

void Flattener::adjustSubviewOp(memref::SubViewOp subviewOp,
                                mlir::OpBuilder &builder) {
  SmallVector<OpFoldResult> newMixedOffsets;
  SmallVector<OpFoldResult> newMixedSizes;
  SmallVector<OpFoldResult> newMixedStrides;
  auto resultMemRefType = inferResultMemRefType(subviewOp);
  LDBG("[here-resultMemref]" << resultMemRefType);
  computeNewSlicingOperands(subviewOp, newMixedOffsets, newMixedSizes,
                            newMixedStrides, builder);
  // get which one to collapse together
  builder.setInsertionPoint(subviewOp);
  auto newSubviewOp = builder.create<memref::SubViewOp>(
      subviewOp.getLoc(), resultMemRefType, subviewOp.getSource(),
      newMixedOffsets, newMixedSizes, newMixedStrides);

  collapsePropagateOrVerify(newSubviewOp.getResult(), subviewOp.getResult());
  updatePreviousType(newSubviewOp.getResult(), subviewOp.getResult().getType());
  replaceOpUsage(subviewOp, newSubviewOp);
  LDBG("Ok deleting subview");
  LDBG("[here-subview]" << subviewOp);
  eraseOp(subviewOp);
  LDBG("[new-subview]" << newSubviewOp);
}

// void Flattener::adjustEmbeddingGatherOp(
//     hfusion::EmbeddingGatherOp embeddingGatherOp, mlir::OpBuilder &builder) {
//   // TODO: adjust numels and offsets
//   embeddingGatherOp.getResult().setType(embeddingGatherOp.getDst().getType());
// }

void Flattener::adjustToTensorOp(bufferization::ToTensorOp op,
                                 mlir::OpBuilder &builder) {
  auto newType = op.getResult().getType().clone(
      utils::getShape(op.getOperand().getType()));
  LDBG("operation result " << op << " " << newType);
  op.getResult().setType(newType);
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
void Flattener::adjustToMemrefOp(bufferization::ToMemrefOp op,
                                 mlir::OpBuilder &builder) {
  auto oldType = cast<MemRefType>(op.getMemref().getType());
  // The shape is collapsed by the flattener, so the layout has to be collapsed
  // together with it.
  auto collapseGroup = getCollapseGroup(op.getMemref());
  bool guaranteedCollapsible =
      !collapseGroup.empty() &&
      memref::CollapseShapeOp::isGuaranteedCollapsible(oldType, collapseGroup);
  MemRefType newType;
  if (guaranteedCollapsible) {
    // The shape is collapsed by the flattener, so the layout has to be
    // collapsed together with it.
    newType =
        memref::CollapseShapeOp::computeCollapsedType(oldType, collapseGroup);
  } else {
    MemRefType::Builder typeBuilder(oldType);
    typeBuilder.setShape(utils::getShape(op.getOperand().getType()));
    if (!collapseGroup.empty())
      typeBuilder.setLayout(MemRefLayoutAttrInterface());
    newType = typeBuilder;
  }
  LDBG("operation result " << op << " " << newType << "\n");
  op.getMemref().setType(newType);
}
#else
void Flattener::adjustToBufferOp(bufferization::ToBufferOp op,
                                 mlir::OpBuilder &builder) {
  auto oldType = cast<MemRefType>(op.getBuffer().getType());
  auto collapseGroup = getCollapseGroup(op.getBuffer());
  bool guaranteedCollapsible =
      !collapseGroup.empty() &&
      memref::CollapseShapeOp::isGuaranteedCollapsible(oldType, collapseGroup);
  MemRefType newType;
  if (guaranteedCollapsible) {
    newType =
        memref::CollapseShapeOp::computeCollapsedType(oldType, collapseGroup);
  } else {
    MemRefType::Builder typeBuilder(oldType);
    typeBuilder.setShape(utils::getShape(op.getOperand().getType()));
    if (!collapseGroup.empty())
      typeBuilder.setLayout(MemRefLayoutAttrInterface());
    newType = typeBuilder;
  }
  LDBG("operation result " << op << " " << newType << "\n");
  op.getBuffer().setType(newType);
}
#endif

void Flattener::adjustCastOp(memref::CastOp castOp, mlir::OpBuilder &builder) {
  auto srcType = cast<MemRefType>(castOp.getSource().getType());
  auto oldResType = cast<MemRefType>(castOp.getResult().getType());

  if (srcType == oldResType ||
      memref::CastOp::areCastCompatible(srcType, oldResType)) {
    updatePreviousType(castOp.getResult());
    return;
  }

  LDBG("[adjustCastOp] source type changed, repairing: " << *castOp);

  SmallVector<int64_t> srcStrides, oldResStrides;
  int64_t srcOffset, oldResOffset;

  MemRefType newResType;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (succeeded(getStridesAndOffset(srcType, srcStrides, srcOffset)) &&
#else
  if (succeeded(srcType.getStridesAndOffset(srcStrides, srcOffset)) &&
#endif
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      succeeded(getStridesAndOffset(oldResType, oldResStrides, oldResOffset))) {
#else
      succeeded(oldResType.getStridesAndOffset(oldResStrides, oldResOffset))) {
#endif
    auto newLayout =
        StridedLayoutAttr::get(castOp->getContext(), oldResOffset, srcStrides);
    newResType = MemRefType::get(srcType.getShape(), srcType.getElementType(),
                                 newLayout, srcType.getMemorySpace());
  } else {
    newResType = srcType;
  }

  updatePreviousType(castOp.getResult());
  castOp.getResult().setType(newResType);
  LDBG("[adjustCastOp] result: " << *castOp);
}

void Flattener::adjustArangeOp(hfusion::ArangeOp arangeOp,
                               mlir::OpBuilder &builder) {
  auto init = arangeOp.getInit();
  auto collapseGroup = this->getCollapseGroup(init);
  auto newType = init.getType();
  LDBG("operation result " << arangeOp << " " << newType);
  auto result = arangeOp.getResultTensor();
  if (result == nullptr)
    return;
  auto previousResultType = cast<ShapedType>(result.getType());
  result.setType(newType);
  SmallVector<Value> newStrides;
  const SmallVector<Value> oldStrides = arangeOp.getStrides();
  for (const auto &group : collapseGroup) {
    // We should use the last stride of this group under the assumption
    // that this multi-dim arange is contiguous.
    newStrides.push_back(oldStrides[group.back()]);
  }

  builder.setInsertionPoint(arangeOp);
  auto newArangeOp = builder.create<hfusion::ArangeOp>(
      arangeOp->getLoc(), arangeOp.getOffset(), newStrides, arangeOp.getInit());
  collapsePropagateOrVerify(newArangeOp.getResult(0), result);
  updatePreviousType(newArangeOp.getResult(0), previousResultType);
  replaceOpUsage(arangeOp, newArangeOp);
  eraseOp(arangeOp);
}

void Flattener::adjustIfOp(scf::IfOp ifOp, OpBuilder &builder) {
  LDBG("[adjustIfOp] Adjusting ifOp of " << *ifOp);
  if (!ifOp.elseBlock()) {
    for (auto [yieldOpr, resultOpr] :
         llvm::zip_equal(ifOp.elseYield()->getOperands(), ifOp->getResults())) {
      if (!hasCollapseGroup(yieldOpr))
        continue;
      updatePreviousType(resultOpr);
      collapsePropagateOrVerify(resultOpr, yieldOpr);
    }
  }

  for (auto [yieldOpr, resultOpr] :
       llvm::zip_equal(ifOp.thenYield()->getOperands(), ifOp->getResults())) {
    if (!hasCollapseGroup(yieldOpr))
      continue;
    updatePreviousType(resultOpr);
    collapsePropagateOrVerify(resultOpr, yieldOpr);
    resultOpr.setType(yieldOpr.getType());
  }
}

void Flattener::adjustFlipOp(hfusion::FlipOp flipOp, mlir::OpBuilder &builder) {
  SmallVector<int64_t> flipAxis = {static_cast<int64_t>(flipOp.getFlipAxis())};
  auto collapseGroups = getCollapseGroup(flipOp.getInput());
  auto adjustedAxis = adjustCollapseDimensionsArray(flipAxis, collapseGroups);
  flipOp.setFlipAxis(adjustedAxis.front());
  for (unsigned i = 0; i < flipOp->getNumResults(); ++i) {
    auto currentRes = flipOp->getResult(i);
    // assign for collapsed
    updatePreviousType(currentRes);
    currentRes.setType(flipOp.getInput().getType());
  }
}

void Flattener::adjustSortOp(hfusion::SortOp sortOp, mlir::OpBuilder &builder) {
  SmallVector<int64_t> sortAxis = {static_cast<int64_t>(sortOp.getSortAxis())};
  auto collapseGroups = getCollapseGroup(sortOp.getOperand());
  auto adjustedAxis = adjustCollapseDimensionsArray(sortAxis, collapseGroups);
  sortOp.setSortAxis(adjustedAxis.front());
  for (unsigned i = 0; i < sortOp->getNumResults(); ++i) {
    auto currentRes = sortOp->getResult(i);
    // assign for collapsed
    updatePreviousType(currentRes);
    currentRes.setType(sortOp.getOperand().getType());
  }
}

void Flattener::adjustForOp(scf::ForOp forOp, OpBuilder &builder) {
  LDBG("[adjustForOp] Adjusting for loop of " << *forOp);
  auto initArgs = forOp.getInitArgs();
  auto iterArgs = forOp.getRegionIterArgs();
  auto results = forOp.getResults();
  for (auto [idx, init] : llvm::enumerate(initArgs)) {
    Value iterArg = iterArgs[idx];
    Value result = results[idx];
    if (!hasCollapseGroup(init))
      continue;
    LDBG("  Processing iter_arg " << idx << ": " << iterArg << " become "
                                  << init.getType());
    updatePreviousType(iterArg);
    collapsePropagateOrVerify(iterArg, init);
    iterArg.setType(init.getType());
    updatePreviousType(result);
    collapsePropagateOrVerify(result, init);
    result.setType(init.getType());
  }
}

void Flattener::adjustYieldOp(scf::YieldOp yieldOp, OpBuilder &builder) {
  LDBG("[adjustYieldOp] Adjusting yield operation");
  for (Value operand : yieldOp.getOperands()) {
    if (!previousType_.contains(operand)) {
      updatePreviousType(operand);
    }
  }
}

LogicalResult Flattener::collapser(Operation *op, OpBuilder &builder) {
  // Check if the operation is skippable
  if (isHeadOperation(op) || isTailOperation(op) || isUnsupportedOp(op)) {
    LLVM_DEBUG(llvm::dbgs() << "Warning: Skipping OP " << *op << "\n";);
    return success();
  }

  // If no operand or result collapses, rebuilding a producer can change the
  // type seen by scope.return. For example, inferring tensor.pad from dynamic
  // padding can lose a declared static extent. Region branches handle their
  // yield and result types together in their own rewrites.
  if (!scopeBoundaryValues.empty() && op->getNumResults() != 0 &&
      !isa<RegionBranchOpInterface>(op)) {
    auto collapses = [&](Value value) {
      auto it = valueToDimIndicesIndex_.find(value);
      if (it == valueToDimIndicesIndex_.end())
        return false;
      ArrayRef<int64_t> dims = dimIndices_[it->second];
      for (size_t i = 1; i < dims.size(); ++i)
        if (isConnected(dims[i - 1], dims[i]))
          return true;
      return false;
    };
    if (llvm::none_of(llvm::concat<Value>(op->getOperands(), op->getResults()),
                      collapses))
      return success();
  }

  if (auto gatherLoadOp = dyn_cast<hfusion::GatherLoadOp>(op)) {
    adjustGatherLoadOp(gatherLoadOp, builder);
    return success();
  }

  if (auto scatterStoreOp = dyn_cast<hfusion::ScatterStoreOp>(op)) {
    adjustScatterStoreOp(scatterStoreOp, builder);
    return success();
  }

  // Check if all operands are collapsed before
  if (!isa<linalg::FillOp>(op) && failed(VerifyCollapsedOperand(op)))
    return failure();

  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    adjustForOp(forOp, builder);
    return success();
  }

  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    adjustIfOp(ifOp, builder);
    return success();
  }

  if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
    adjustYieldOp(yieldOp, builder);
    return success();
  }

  // This is manual check for non linalg operations, dont forget to set the
  // previous types
  if (auto cumsumOp = dyn_cast<hfusion::CumsumOp>(op)) {
    adjustCumOp(cumsumOp, builder);
    return success();
  }

  if (auto cumprodOp = dyn_cast<hfusion::CumprodOp>(op)) {
    adjustCumOp(cumprodOp, builder);
    return success();
  }

  if (options.registerBased) {
    if (auto cummaxOp = dyn_cast<hfusion::CummaxOp>(op)) {
      adjustCumOp(cummaxOp, builder);
      return success();
    }

    if (auto cumminOp = dyn_cast<hfusion::CumminOp>(op)) {
      adjustCumOp(cumminOp, builder);
      return success();
    }
  }

  if (auto padOp = dyn_cast<tensor::PadOp>(op)) {
    adjustPadOp(padOp, builder);
    return success();
  }

  if (auto gatherOp = dyn_cast<hfusion::GatherOp>(op)) {
    adjustGatherOp(gatherOp, builder);
    return success();
  }

  if (auto concatOp = dyn_cast<tensor::ConcatOp>(op)) {
    adjustConcatOp(concatOp);
    return success();
  }

  if (auto interleaveOp = dyn_cast<hfusion::InterleaveOp>(op)) {
    adjustInterleaveOp(interleaveOp);
    return success();
  }

  if (auto deinterleaveOp = dyn_cast<hfusion::DeinterleaveOp>(op)) {
    adjustDeinterleaveOp(deinterleaveOp);
    return success();
  }

  if (auto tensorExtractOp = dyn_cast<tensor::ExtractOp>(op)) {
    adjustExtractOpIndices(tensorExtractOp, builder);
    return success();
  }

  if (auto tensorInsertOp = dyn_cast<tensor::InsertOp>(op)) {
    adjustInsertOpIndices(tensorInsertOp, builder);
    return success();
  }

  if (auto extractSliceOp = dyn_cast<tensor::ExtractSliceOp>(op)) {
    adjustExtractSliceOp(extractSliceOp, builder);
    return success();
  }

  if (auto insertSliceOp = dyn_cast<tensor::InsertSliceOp>(op)) {
    adjustInsertSliceOp(insertSliceOp, builder);
    return success();
  }

  // if (auto embeddingGatherOp = dyn_cast<hfusion::EmbeddingGatherOp>(op)) {
  //   adjustEmbeddingGatherOp(embeddingGatherOp, builder);
  //   return success();
  // }

  if (options.registerBased) {
    if (auto indirectLoadOp = dyn_cast<hfusion::IndirectLoadOp>(op)) {
      adjustIndirectLoadOp(indirectLoadOp, builder);
      return success();
    }
  }

  if (auto memrefLoadOp = dyn_cast<memref::LoadOp>(op)) {
    adjustMemrefLoadOp(memrefLoadOp, builder);
    return success();
  }

  if (auto memrefStoreOp = dyn_cast<memref::StoreOp>(op)) {
    adjustMemrefStoreOp(memrefStoreOp, builder);
    return success();
  }

  if (auto subviewOp = dyn_cast<memref::SubViewOp>(op)) {
    adjustSubviewOp(subviewOp, builder);
    return success();
  }

  if (auto toTensorOp = dyn_cast<bufferization::ToTensorOp>(op)) {
    adjustToTensorOp(toTensorOp, builder);
    return success();
  }

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (auto toMemrefOp = dyn_cast<bufferization::ToMemrefOp>(op)) {
    adjustToMemrefOp(toMemrefOp, builder);
#else
  if (auto toMemrefOp = dyn_cast<bufferization::ToBufferOp>(op)) {
    adjustToBufferOp(toMemrefOp, builder);
#endif
    return success();
  }

  if (auto arangeOp = dyn_cast<hfusion::ArangeOp>(op)) {
    adjustArangeOp(arangeOp, builder);
    return success();
  }

  if (auto flipOp = dyn_cast<hfusion::FlipOp>(op)) {
    adjustFlipOp(flipOp, builder);
    return success();
  }

  if (auto sortOp = dyn_cast<hfusion::SortOp>(op)) {
    adjustSortOp(sortOp, builder);
    return success();
  }

  if (isa_and_present<hfusion::MulExtOp>(op) ||
      isa_and_present<hfusion::MulExtUiOp>(op)) {
    adjustResultTypeFromOperand(op);
    return success();
  }

  if (auto memrefCastOp = dyn_cast<memref::CastOp>(op)) {
    adjustCastOp(memrefCastOp, builder);
    return success();
  }

  if (auto castOp = dyn_cast<memref::MemorySpaceCastOp>(op)) {
    LDBG("Before adjustResultTypeFromOperand: castOp = " << *castOp);
    auto dst = castOp.getDest();
    auto maybeDstOrigAddrSpace =
        hivm::getOptionalHIVMAddressSpace(dst.getType());
    adjustResultTypeFromOperand(op);
    // fix AddressSpace
    auto updatedDst = castOp.getDest();
    if (maybeDstOrigAddrSpace.has_value()) {
      auto dstOrigAddrSpaceAttr = hivm::AddressSpaceAttr::get(
          op->getContext(), maybeDstOrigAddrSpace.value());
      hivm::modifyBaseMemRefTypeScope(updatedDst, dstOrigAddrSpaceAttr);
    } else {
      // use the default address space
      auto dstOldType = dyn_cast<BaseMemRefType>(updatedDst.getType());
      auto dstNewType = hivm::getBaseMemRefTypeWithNewScope(dstOldType, 0);
      updatedDst.setType(dstNewType);
    }
    LDBG("After  adjustResultTypeFromOperand: castOp = " << *castOp);
    return success();
  }

  if (isa<arith::SelectOp>(op)) {
    adjustSelectOp(op, builder);
    return success();
  }

  linalg::LinalgOp linalgOp = dyn_cast<linalg::LinalgOp>(op);
  // If the operation is not a linalg op, we can skip the rest of the checks
  if (!linalgOp)
    return success();

  // Check if op has only one init operand (for linalg ops)
  if (op->getNumResults() != linalgOp.getNumDpsInits()) {
    llvm::errs()
        << "Warning: Op should have exactly same number of result as init "
        << *op << "\n";
    return failure();
  }

  // Check if the operation is "legal" (i.e., supported for collapsing)
  if (!isLegalOp(op)) {
    llvm::errs() << "Warning: Unsupported operation for collapsing: " << *op
                 << "\n";
    return failure();
  }

  // Get the collapsed types from the init operands and modify the existing
  // operation's result types
  if (auto dpsLikeOp = dyn_cast<DestinationStyleOpInterface>(op)) {
    adjustResultType(dpsLikeOp);
  }

  // Handle Reduce and Broadcast ops
  if (auto reduceOp = dyn_cast<linalg::ReduceOp>(op)) {
    adjustReduceLikeOpBody(reduceOp);
  } else if (auto reduceWithIndexOp =
                 dyn_cast<hfusion::ReduceWithIndexOp>(op)) {
    adjustReduceLikeOpBody(reduceWithIndexOp);
  } else if (auto broadcastOp = dyn_cast<linalg::BroadcastOp>(op)) {
    adjustBroadcastOp(broadcastOp, builder);
  } else if (auto transposeOp = dyn_cast<linalg::TransposeOp>(op)) {
    adjustTransposeOp(transposeOp, builder);
  }
  return success();
}

std::optional<SmallVector<OpFoldResult>>
Flattener::tryGetOriginalSliceMixedSizes(Value value) const {
  DenseSet<Value> visited;
  Value current = value;

  // Walk back through replacement chain:
  // new collapsed value -> old pre-flatten value

  while (true) {
    if (auto replIt = valueReplacement.find(current);
        replIt != valueReplacement.end()) {
      Value prev = replIt->second;
      if (!visited.insert(prev).second)
        break;
      current = prev;
      continue;
    }

    Operation *defOp = current.getDefiningOp();
    auto mask = sliceDroppedDims_.find(defOp);
    if (mask != sliceDroppedDims_.end()) {
      // Slice sizes are in source-axis order. Consumers of this result need
      // one size per retained axis, including any retained singleton axes.
      auto sizes = cast<OffsetSizeAndStrideOpInterface>(defOp).getMixedSizes();
      SmallVector<OpFoldResult> resultSizes;
      for (auto [axis, size] : llvm::enumerate(sizes))
        if (!mask->second[axis])
          resultSizes.push_back(size);
      return resultSizes;
    }

    if (!defOp || defOp->getNumOperands() == 0)
      break;
    if (!isa<memref::CastOp, memref::ReinterpretCastOp, memref::ExpandShapeOp,
             memref::CollapseShapeOp>(defOp))
      break;
    Value operand = defOp->getOperand(0);
    if (!visited.insert(operand).second)
      break;
    current = operand;
  }

  return std::nullopt;
}

SmallVector<OpFoldResult>
Flattener::getMixedSizesForTailExpand(Value collapsedVal,
                                      Type expandedType) const {
  int64_t expectedRank =
      static_cast<int64_t>(utils::getShapeRank(expandedType).value_or(0));

  // For flatten-out, prefer the original slicing provenance.
  // This preserves runtime tail sizes like [%29, %30, 1].
  if (auto recovered = tryGetOriginalSliceMixedSizes(collapsedVal)) {
    if (static_cast<int64_t>(recovered->size()) == expectedRank)
      return *recovered;
  }

  // Fallback to the old behavior for non-slicing cases.
  return getFlattenMixedSizes(collapsedVal);
}

void Flattener::adjustReturnOp(Operation *op, OpBuilder &builder) const {
  SmallVector<Value> newOperands;
  bool needsUpdate = false;
  const auto &funcResults =
      op->getParentOfType<func::FuncOp>().getFunctionType().getResults();

  for (const auto &[idx, operand] : llvm::enumerate(op->getOperands())) {
    bool skipExpand = isValueFromHead(operand);
    skipExpand |= !valueToDimIndicesIndex_.contains(operand);
    if (skipExpand) {
      LLVM_DEBUG(llvm::dbgs() << "Operand can be skipped " << operand << "\n";);
      newOperands.push_back(operand);
      continue;
    }
    CollapseGroup collapseGroup = getCollapseGroup(operand);
    if (!collapseGroup.empty() &&
        collapseGroup.size() <
            utils::getShapeRank(funcResults[idx]).value_or(0)) {
      builder.setInsertionPoint(op);
      // Use the function's return type instead of computing it
      auto expandedType = cast<RankedTensorType>(funcResults[idx]);
      auto mixedSize = getMixedSizesForTailExpand(operand, expandedType);
      if (mixedSize.empty()) {
        LLVM_DEBUG(llvm::dbgs()
                       << "Failed to recover mixed sizes for tail expand\n";);
        return;
      }
      auto expandOp = builder.create<tensor::ExpandShapeOp>(
          op->getLoc(), expandedType, operand, collapseGroup, mixedSize);
      newOperands.push_back(expandOp.getResult());
      needsUpdate = true;
    } else {
      newOperands.push_back(operand);
    }
  }
  if (needsUpdate) {
    op->setOperands(newOperands);
  }
}

template <typename OpTy>
FailureOr<Operation *> Flattener::expandForTail(OpTy &tensorOutOp,
                                                Value &collapsedVal,
                                                OpBuilder &builder) {
  LLVM_DEBUG(llvm::dbgs() << "\nCollapsing " << collapsedVal << "\n";);
  if (!previousType_.contains(collapsedVal)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Source is not expandable, previousType_ not found"
               << "\n");
    return failure();
  }

  if (!hasCollapseGroup(collapsedVal)) {
    LLVM_DEBUG(llvm::dbgs()
               << "Source is not expandable, collapse group not found"
               << "\n");
    return failure();
  }

  CollapseGroup collapseGroup = getCollapseGroup(collapsedVal);
  if (collapseGroup.empty()) {
    LLVM_DEBUG(llvm::dbgs() << "Collapse group invalid"
                            << "\n");
    return failure();
  }

  auto expandedType = previousType_.at(collapsedVal);
  builder.setInsertionPoint(tensorOutOp);

  auto mixedSize = getMixedSizesForTailExpand(collapsedVal, expandedType);
  if (mixedSize.empty()) {
    LLVM_DEBUG(llvm::dbgs()
                   << "Failed to recover mixed sizes for tail expand\n";);
    return failure();
  }

  if (isa<RankedTensorType>(expandedType)) {
    auto expandOp = builder.create<tensor::ExpandShapeOp>(
        tensorOutOp.getLoc(), expandedType, collapsedVal, collapseGroup,
        mixedSize);
    return expandOp.getOperation();
  }
  auto expandedMemrefType = memref::ExpandShapeOp::computeExpandedType(
      cast<MemRefType>(collapsedVal.getType()), expandedType.getShape(),
      collapseGroup);
  if (failed(expandedMemrefType))
    return failure();
  auto expandOp = builder.create<memref::ExpandShapeOp>(
      tensorOutOp.getLoc(), expandedMemrefType.value(), collapsedVal,
      collapseGroup, mixedSize);
  if (expandedMemrefType.value() != expandedType) {
    LDBG(
        "[ExpansionForTail] expected type is different with the expanded type: "
        << expandedMemrefType.value() << " " << expandedType);
    if (memref::CastOp::areCastCompatible(expandedMemrefType.value(),
                                          cast<MemRefType>(expandedType))) {
      auto castOp = builder.create<memref::CastOp>(
          tensorOutOp.getLoc(), expandedType, expandOp.getResult());
      return castOp.getOperation();
    }
    SmallVector<int64_t> targetStrides;
    int64_t targetOffset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(cast<MemRefType>(expandedType),
#else
    if (failed(cast<MemRefType>(expandedType.getStridesAndOffset(),
#endif
                                   targetStrides, targetOffset))) {
      return failure();
    }
    SmallVector<OpFoldResult> targetSizes(mixedSize.begin(), mixedSize.end());
    SmallVector<OpFoldResult> targetMixedStrides;
    for (int64_t stride : targetStrides) {
      if (ShapedType::isDynamic(stride))
        return failure();
      targetMixedStrides.push_back(builder.getIndexAttr(stride));
    }
    OpFoldResult offsetFold;
    if (ShapedType::isDynamic(targetOffset)) {
      auto extractOp = builder.create<memref::ExtractStridedMetadataOp>(
          tensorOutOp.getLoc(), expandOp.getResult());
      offsetFold = extractOp.getOffset();
    } else {
      offsetFold = builder.getIndexAttr(targetOffset);
    }
    auto reinterpreted = builder.create<memref::ReinterpretCastOp>(
        tensorOutOp.getLoc(), cast<MemRefType>(expandedType),
        expandOp.getResult(), offsetFold, targetSizes, targetMixedStrides);
    return reinterpreted.getOperation();
  }
  return expandOp.getOperation();
}

// TODO: Check whether they have common interfaces
template <typename OpTy>
void Flattener::adjustTensorOutOpSource(OpTy tensorOutOp, OpBuilder &builder) {
  Value source = tensorOutOp.getSource();
  if (!utils::getShapeRank(source).value_or(0))
    return;
  if (isValueFromHead(source))
    return;
  if (!hasCollapseGroup(source))
    return;
  auto expandOp = expandForTail(tensorOutOp, source, builder);
  if (succeeded(expandOp)) {
    tensorOutOp.getSourceMutable().assign(expandOp.value()->getResult(0));
    return;
  }
  llvm::report_fatal_error("tensor expand op collapse out op source failed");
}

template <typename OpTy>
void Flattener::adjustTensorOutOpSrc(OpTy tensorOutOp, OpBuilder &builder) {
  Value source = tensorOutOp.getSrc();
  if (isValueFromHead(source))
    return;
  if (!utils::getShapeRank(source).value_or(0))
    return;
  if (!hasCollapseGroup(source))
    return;
  auto expandOp = expandForTail(tensorOutOp, source, builder);
  if (!failed(expandOp)) {
    tensorOutOp.getSrcMutable().assign(expandOp.value()->getResult(0));
    return;
  }
  llvm::report_fatal_error("tensor expand op collapse out op src failed");
}

template <typename OpTy>
void Flattener::adjustMemrefOutOpSrc(OpTy memrefOutOp, OpBuilder &builder) {
  Value source = memrefOutOp.getSrc();
  if (isValueFromHead(source))
    return;
  if (!utils::getShapeRank(source).value_or(0))
    return;
  if (!hasCollapseGroup(source))
    return;
  auto expandOp = expandForTail(memrefOutOp, source, builder);
  if (!failed(expandOp)) {
    memrefOutOp.getSrcMutable().assign(expandOp.value()->getResult(0));
    return;
  }
  llvm::report_fatal_error("memref expand op collapse failed");
}

void Flattener::eraseOp(mlir::Operation *op) {
  const auto *pos = llvm::find(flattenerWorkList, op);
  if (pos != flattenerWorkList.end()) {
    flattenerWorkList.erase(pos);
  }
  for (auto res : op->getResults()) {
    valueToDimIndicesIndex_.erase(res);
    previousType_.erase(res);
  }
  markToDelete.insert(op);
}

void Flattener::replaceOpUsage(Operation *oldOp, Operation *newOp) {
  oldOp->replaceAllUsesWith(newOp);
  for (auto [newValue, oldValue] :
       llvm::zip_equal(newOp->getResults(), oldOp->getResults())) {
    valueReplacement[newValue] = oldValue;
  }
}
} // namespace detail
} // namespace hfusion
} // namespace mlir
