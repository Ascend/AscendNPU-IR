//===------------------------- Util.cpp -----------------------------------===//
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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/AlignBuffer/Util.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Target/NPU/NPUArchitectureFeatures.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/LogicalResult.h"
#include <limits>

#define DEBUG_TYPE "hivm-align-buffer-util"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::hivm;
using UnrealizedCastOpVec = SmallVector<UnrealizedConversionCastOp>;
using FailureOrCastVec = FailureOr<UnrealizedCastOpVec>;

namespace {
int getPrevAlignDimBeforeDrop(int postDim,
                              const llvm::SmallBitVector &droppedDims) {
  int prevDim = droppedDims.find_first_unset();
  for (int i = 1; i <= postDim; ++i) {
    if (prevDim == -1) {
      return -1;
    }
    prevDim = droppedDims.find_next_unset(prevDim);
  }
  return prevDim;
}

int getPostAlignDimAfterDrop(int prevDim,
                             const llvm::SmallBitVector &droppedDims) {
  int postDim = -1;
  int curDim = droppedDims.find_first_unset();
  while (curDim <= prevDim && curDim != -1) {
    postDim++;
    curDim = droppedDims.find_next_unset(curDim);
  };
  return postDim;
}

int countNotOneDim(const ReassociationIndices &reassociation,
                   const ArrayRef<int64_t> shape,
                   std::optional<int> &lastDimOfNotOne) {
  int counterOfNotOne = 0;
  for (auto it = reassociation.rbegin(); it < reassociation.rend(); it++) {
    if (shape[*it] == 1) {
      continue;
    }
    counterOfNotOne++;
    if (!lastDimOfNotOne.has_value()) {
      lastDimOfNotOne = *it;
    }
  }
  return counterOfNotOne;
}

std::optional<int> getExpandedDim(
    int dim, const ArrayRef<ReassociationIndices> &expandReassociations,
    const ArrayRef<int64_t> expandShape, std::string alignDimAttrName) {
  std::optional<int> lastDimOfNotOne = std::nullopt;
  assert(dim >= 0 && dim < static_cast<int>(expandReassociations.size()));
  int counterOfNotOne =
      countNotOneDim(expandReassociations[dim], expandShape, lastDimOfNotOne);

  if (alignDimAttrName == hivm::AllocAlignDimsAttr::name.str()) {
    if (counterOfNotOne > 1) {
      return std::nullopt;
    }
    return lastDimOfNotOne.value_or(expandReassociations[dim].back());
  }

  if (alignDimAttrName == hivm::StrideAlignDimsAttr::name.str()) {
    return lastDimOfNotOne.value_or(expandReassociations[dim].back());
  }
  llvm::report_fatal_error("unsupport propagation mode");
}

std::optional<int>
getCollapsedDim(int dim,
                const ArrayRef<ReassociationIndices> &collapseReassociations,
                ArrayRef<int64_t> collapseSrcShapes,
                std::string alignDimAttrName, bool isContiguous = true) {
  for (size_t i = 0; i < collapseReassociations.size(); i++) {
    const auto &group = collapseReassociations[i];
    if (group.back() < dim) {
      continue;
    }

    std::optional<int> lastDimOfNotOne = std::nullopt;
    int counterOfNotOne =
        countNotOneDim(group, collapseSrcShapes, lastDimOfNotOne);

    if (alignDimAttrName == hivm::StrideAlignDimsAttr::name.str()) {
      if (!lastDimOfNotOne.has_value()) {
        return i;
      }
      if (lastDimOfNotOne.value() <= dim) {
        return i;
      }
      // `dim` falls before the last non-unit dim: not collapsible as-is. We may
      // borrow a non-unit dim to stand in for it, but only when the unit prefix
      // of this group (every dim from the group start up to and including
      // `dim`) carries no stride meaning and the source memref is contiguous so
      // stride relations hold across dims.
      auto allOnesFromGroupStartToDim = [&]() {
        for (int d : group) {
          if (d > dim) {
            break;
          }
          if (collapseSrcShapes[d] != 1) {
            return false;
          }
        }
        return true;
      };
      if (!isContiguous || !allOnesFromGroupStartToDim()) {
        return std::nullopt;
      }
      // Borrow from a preceding group: walk groups towards lower indices,
      // skipping any that are all-unit, and return the first one that holds a
      // non-unit dim.
      for (int j = static_cast<int>(i) - 1; j >= 0; --j) {
        std::optional<int> prevLastDimOfNotOne = std::nullopt;
        if (countNotOneDim(collapseReassociations[j], collapseSrcShapes,
                           prevLastDimOfNotOne) > 0) {
          return j;
        }
      }
      return std::nullopt;
    }

    if (alignDimAttrName == hivm::AllocAlignDimsAttr::name.str()) {
      if (counterOfNotOne > 1) {
        return std::nullopt;
      } else {
        return i;
      }
    }
  }
  llvm::report_fatal_error("unsupported propagation mode");
}

template <typename OP, typename = std::enable_if_t<
                           std::is_same_v<OP, memref::CollapseShapeOp> ||
                           std::is_same_v<OP, memref::ExpandShapeOp> ||
                           std::is_same_v<OP, memref::ReshapeOp>>>
LogicalResult propagateAlignInfoByCollapse(
    PatternRewriter &rewriter, OP op,
    const ArrayRef<ReassociationIndices> &reassociations,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str(),
    bool isPropagateUp = true) {
  if constexpr (std::is_same_v<OP, memref::ReshapeOp>) {
    auto srcType = op.getSource().getType();
    auto resultType = op.getResult().getType();
    if ((!isPropagateUp && srcType.getRank() < resultType.getRank()) ||
        (isPropagateUp && srcType.getRank() > resultType.getRank())) {
      return op->emitError() << "should be collapse behavior when propagete"
                             << (isPropagateUp ? "up" : "down");
    }
  }

  auto propagateFromValue = isPropagateUp ? op.getResult() : op.getViewSource();
  auto propagateToValue = isPropagateUp ? op.getViewSource() : op.getResult();

  LDBG("op propagate " << (isPropagateUp ? "up" : "down") << ": " << op);
  LLVM_DEBUG(dump(alignDims, alignBytes, DEBUG_TYPE));

  auto propagateFromTy = cast<MemRefType>(propagateFromValue.getType());
  auto propagateFromShapes = propagateFromTy.getShape();
  // Borrowing across dims is only sound for a contiguous source memref, where
  // stride relations hold. The borrow paths are gated on this flag.
  bool isContiguous = propagateFromTy.getLayout().getAffineMap().isIdentity();
  llvm::SmallVector<int32_t> mappedAlignDims(alignDims.size());
  for (size_t i = 0; i < alignDims.size(); ++i) {
    auto mappedDim =
        getCollapsedDim(alignDims[i], reassociations, propagateFromShapes,
                        alignDimAttrName, isContiguous);
    if (!mappedDim.has_value()) {
      // An internal row boundary may disappear in a flat debug view. Keep
      // constraints on the source when they already require no padding.
      if (alignDimAttrName == hivm::StrideAlignDimsAttr::name.str() &&
          isContiguous && propagateFromTy.hasStaticShape()) {
        auto target = hacc::utils::getTargetDevice(
            op->template getParentOfType<ModuleOp>());
        bool isRegBased =
            target && *target != hacc::TargetDevice::Unknown &&
            bishengir::npu::getExecutionModel(hacc::getArchitecture(*target)) ==
                bishengir::npu::ExecutionModel::kRegBased;
        auto units = utils::collectAlignUnits<MemRefType>(
            alignDims, alignBytes, propagateFromTy, isRegBased);
        if (units.size() == propagateFromShapes.size() + 1) {
          SmallVector<OpFoldResult> shape;
          for (int64_t size : propagateFromShapes)
            shape.push_back(rewriter.getIndexAttr(size));
          auto [aligned, original] =
              calculateAlignedShape(rewriter, op.getLoc(), shape, units);
          if (isEqualConstantIntOrValueArray(aligned, original))
            return rewriter.notifyMatchFailure(
                op, "source already satisfies stride alignment");
        }
      }
      return op.emitError() << "cannot align " << alignDims[i] << " axis for "
                            << propagateFromValue;
    }
    mappedAlignDims[i] = mappedDim.value();
  }

  LDBG("after propagation");
  LLVM_DEBUG(dump(mappedAlignDims, alignBytes, DEBUG_TYPE));
  auto [adjustAlignDims, adjustAlignBytes] =
      adjustAlignInfo(op, propagateToValue, mappedAlignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, op.getLoc(), propagateToValue, adjustAlignDims,
                    adjustAlignBytes, alignDimAttrName, alignBytesAttrName);
  return success();
}

template <typename OP, typename = std::enable_if_t<
                           std::is_same_v<OP, memref::CollapseShapeOp> ||
                           std::is_same_v<OP, memref::ExpandShapeOp> ||
                           std::is_same_v<OP, memref::ReshapeOp>>>
LogicalResult propagateAlignInfoByExpand(
    PatternRewriter &rewriter, OP op,
    const ArrayRef<ReassociationIndices> &reassociations,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str(),
    bool isPropagateUp = true) {
  if constexpr (std::is_same_v<OP, memref::ReshapeOp>) {
    auto srcType = op.getSource().getType();
    auto resultType = op.getResult().getType();
    if ((isPropagateUp && srcType.getRank() < resultType.getRank()) ||
        (!isPropagateUp && srcType.getRank() > resultType.getRank())) {
      return op->emitError() << "should be expand behavior when propagete"
                             << (isPropagateUp ? "up" : "down");
    }
  }

  LDBG("op propagate " << (isPropagateUp ? "up" : "down") << ": " << op);
  LLVM_DEBUG(dump(alignDims, alignBytes, DEBUG_TYPE));

  auto propagateFromValue = isPropagateUp ? op.getResult() : op.getViewSource();
  auto propagateToValue = isPropagateUp ? op.getViewSource() : op.getResult();
  auto propagateToValueShape =
      cast<ShapedType>(propagateToValue.getType()).getShape();
  llvm::SmallVector<int32_t> mappedAlignDims(alignDims.size());
  for (size_t i = 0; i < alignDims.size(); ++i) {
    auto mappedDim = getExpandedDim(alignDims[i], reassociations,
                                    propagateToValueShape, alignDimAttrName);
    if (!mappedDim.has_value()) {
      return op.emitError() << "cannot align " << alignDims[i] << " axis for "
                            << propagateFromValue;
    }
    mappedAlignDims[i] = mappedDim.value();
  }
  LDBG("after propagation");
  LLVM_DEBUG(dump(mappedAlignDims, alignBytes, DEBUG_TYPE));

  auto [adjustAlignDims, adjustAlignBytes] =
      adjustAlignInfo(op, propagateToValue, mappedAlignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, op.getLoc(), propagateToValue, adjustAlignDims,
                    adjustAlignBytes, alignDimAttrName, alignBytesAttrName);

  return success();
}

//===----------------------------------------------------------------------===//
// Propagate align downs
//===----------------------------------------------------------------------===//

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, memref::CastOp castOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      castOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  if (alignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, castOp.getLoc(), castOp.getResult(), alignDims,
                    alignBytes, alignDimAttrName, alignBytesAttrName);
  return success();
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, memref::SubViewOp subviewOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      subviewOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  llvm::SmallBitVector droppedDims = subviewOp.getDroppedDims();
  if (droppedDims.all()) {
    return failure();
  }
  llvm::SmallVector<int32_t> mappedAlignDims(alignDims.size());
  for (size_t i = 0; i < alignDims.size(); ++i) {
    mappedAlignDims[i] = getPostAlignDimAfterDrop(alignDims[i], droppedDims);
    if (mappedAlignDims[i] == -1) {
      return failure();
    }
  }
  if (mappedAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, subviewOp.getLoc(), subviewOp.getResult(),
                    mappedAlignDims, alignBytes, alignDimAttrName,
                    alignBytesAttrName);
  return success();
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, memref::CollapseShapeOp collapseOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      collapseOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  auto reassociations = collapseOp.getReassociationIndices();
  return propagateAlignInfoByCollapse<memref::CollapseShapeOp>(
      rewriter, collapseOp, reassociations, alignDims, alignBytes,
      alignDimAttrName, alignBytesAttrName, false /*isPropagateUp*/);
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, memref::ExpandShapeOp expandOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      expandOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  auto reassociations = expandOp.getReassociationIndices();
  return propagateAlignInfoByExpand<memref::ExpandShapeOp>(
      rewriter, expandOp, reassociations, alignDims, alignBytes,
      alignDimAttrName, alignBytesAttrName, false /*isPropagateUp*/);
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, memref::ReshapeOp reshapeOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      reshapeOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  auto srcType = reshapeOp.getSource().getType();
  auto resultType = reshapeOp.getResult().getType();
  auto mayReassociations =
      getReassociationIndicesForReshape(srcType, resultType);
  if (!mayReassociations.has_value()) {
    reshapeOp.emitError("cannot be inference alignment");
    return failure();
  }

  if (srcType.getRank() > resultType.getRank()) {
    // Treat as memref.collapse_shape
    return propagateAlignInfoByCollapse<memref::ReshapeOp>(
        rewriter, reshapeOp, mayReassociations.value(), alignDims, alignBytes,
        alignDimAttrName, alignBytesAttrName, false /*isPropagateUp*/);
  } else {
    // Treat as memref.expand_shape
    return propagateAlignInfoByExpand<memref::ReshapeOp>(
        rewriter, reshapeOp, mayReassociations.value(), alignDims, alignBytes,
        alignDimAttrName, alignBytesAttrName, false /*isPropagateUp*/);
  }
  llvm::report_fatal_error("");
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, hivm::BitcastOp bitcastOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto maybeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      bitcastOp.getResult(), hivm::StrideAlignDimsAttr::name);
  if (maybeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  if (alignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, bitcastOp.getLoc(), bitcastOp.getResult(),
                    alignDims, alignBytes, alignDimAttrName,
                    alignBytesAttrName);
  return success();
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, scf::ForOp scfForOp, Value v,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto inits = scfForOp.getInitArgs();
  auto it = std::find(inits.begin(), inits.end(), v);
  assert(it != inits.end() && "only support scf for init as users");
  unsigned initIndx = static_cast<unsigned>(it - inits.begin());
  auto mayResultBeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      scfForOp.getResult(initIndx), hivm::StrideAlignDimsAttr::name);
  auto mayIterArgBeAnnotateOpWithAttr = utils::getAnnotateOpWithAttr(
      scfForOp.getRegionIterArgs()[initIndx], hivm::StrideAlignDimsAttr::name);
  if (mayResultBeAnnotateOpWithAttr.has_value() &&
      mayIterArgBeAnnotateOpWithAttr.has_value()) {
    // already propagate down
    return failure();
  }
  if (alignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, scfForOp.getLoc(), scfForOp.getResult(initIndx),
                    alignDims, alignBytes, alignDimAttrName,
                    alignBytesAttrName);
  createAlignMarkOp(rewriter, scfForOp.getLoc(),
                    scfForOp.getRegionIterArgs()[initIndx], alignDims,
                    alignBytes, alignDimAttrName, alignBytesAttrName);
  return success();
}

LogicalResult propagateAlignDown(
    PatternRewriter &rewriter, scf::YieldOp scfYieldOp, Value v,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {

  auto parentOp = scfYieldOp->getParentOp();
  if (!isa<scf::IfOp>(parentOp)) {
    return failure();
  }
  auto ifOp = cast<scf::IfOp>(parentOp);
  auto yieldOperands = scfYieldOp->getOperands();
  auto it = std::find(yieldOperands.begin(), yieldOperands.end(), v);
  unsigned yieldIndx = static_cast<unsigned>(it - yieldOperands.begin());
  auto result = ifOp->getResult(yieldIndx);
  auto mayAnnotateOp =
      utils::getAnnotateOpWithAttr(result, hivm::StrideAlignDimsAttr::name);
  if (!mayAnnotateOp.has_value()) {
    createAlignMarkOp(rewriter, ifOp.getLoc(), ifOp.getResult(yieldIndx),
                      alignDims, alignBytes, alignDimAttrName,
                      alignBytesAttrName);
    return success();
  }

  auto alreadyAnnotateOp = mayAnnotateOp.value();
  auto alreadyAlignDims =
      alreadyAnnotateOp->getAttrOfType<DenseI32ArrayAttr>(alignDimAttrName);
  auto alreadyAlignBytes =
      alreadyAnnotateOp->getAttrOfType<DenseI32ArrayAttr>(alignBytesAttrName);
  auto [unionAlignDims, unionAlignBytes] = unionAlignInfo(
      alreadyAlignDims, alreadyAlignBytes, alignDims, alignBytes);

  if (util::AlignInfo(alignDims, alignBytes) ==
      util::AlignInfo(unionAlignDims, unionAlignBytes)) {
    return failure();
  }
  rewriter.modifyOpInPlace(
      alreadyAnnotateOp,
      [&rewriter, &alreadyAnnotateOp, &alignDimAttrName, &alignBytesAttrName,
       unionAlignDims = unionAlignDims, unionAlignBytes = unionAlignBytes]() {
        alreadyAnnotateOp->setAttr(
            alignDimAttrName, DenseI32ArrayAttr::get(rewriter.getContext(),
                                                     ArrayRef(unionAlignDims)));
        alreadyAnnotateOp->setAttr(
            alignBytesAttrName,
            DenseI32ArrayAttr::get(rewriter.getContext(),
                                   ArrayRef(unionAlignBytes)));
      });
  return success();
}

/// Propagate the align info down to leaf operand. It return failure if
/// propagate fails or already propagated without modification
LogicalResult propagateDownAlignInfo(
    PatternRewriter &rewriter, Value v, ArrayRef<int32_t> alignDims,
    ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  bool isAlreadyPropagated = true;
  for (Operation *user : v.getUsers()) {
    auto result =
        TypeSwitch<Operation *, LogicalResult>(user)
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](memref::CastOp castOp) {
              return propagateAlignDown(rewriter, castOp, alignDims, alignBytes,
                                        alignDimAttrName, alignBytesAttrName);
            })
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](memref::SubViewOp subviewOp) {
              return propagateAlignDown(rewriter, subviewOp, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](memref::CollapseShapeOp collapseOp) {
              return propagateAlignDown(rewriter, collapseOp, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](memref::ExpandShapeOp expandOp) {
              return propagateAlignDown(rewriter, expandOp, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](memref::ReshapeOp reshapeOp) {
              return propagateAlignDown(rewriter, reshapeOp, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](hivm::BitcastOp bitcastOp) {
              return propagateAlignDown(rewriter, bitcastOp, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &v, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](scf::ForOp scfForOp) {
              return propagateAlignDown(rewriter, scfForOp, v, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Case([&rewriter, &v, &alignDims, &alignBytes, &alignDimAttrName,
                   &alignBytesAttrName](scf::YieldOp scfYieldOp) {
              if (hacc::utils::isRegBasedArch(
                      scfYieldOp->getParentOfType<ModuleOp>()))
                return failure();
              return propagateAlignDown(rewriter, scfYieldOp, v, alignDims,
                                        alignBytes, alignDimAttrName,
                                        alignBytesAttrName);
            })
            .Default([](Operation *) { return failure(); });
    if (succeeded(result)) {
      isAlreadyPropagated = false;
    }
  }
  return isAlreadyPropagated ? failure() : success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, memref::CastOp castOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto [adjustAlignDims, adjustAlignBytes] =
      adjustAlignInfo(castOp, castOp.getViewSource(), alignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, castOp.getLoc(), castOp.getViewSource(),
                    adjustAlignDims, adjustAlignBytes, alignDimAttrName,
                    alignBytesAttrName);
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, memref::SubViewOp subviewOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  SmallVector<int32_t> mappedAlignDims(alignDims.size());
  llvm::SmallBitVector droppedDims = subviewOp.getDroppedDims();
  for (size_t i = 0; i < alignDims.size(); ++i) {
    mappedAlignDims[i] = getPrevAlignDimBeforeDrop(alignDims[i], droppedDims);
  }
  auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
      subviewOp, subviewOp.getViewSource(), mappedAlignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, subviewOp.getLoc(), subviewOp.getViewSource(),
                    adjustAlignDims, adjustAlignBytes, alignDimAttrName,
                    alignBytesAttrName);
  return success();
}

mlir::LogicalResult
propagateAlignUp([[maybe_unused]] mlir::PatternRewriter &rewriter,
                 annotation::MarkOp markOp, memref::ViewOp viewOp,
                 ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes) {
  auto viewType = viewOp.getType();
  for (size_t i = 0; i < alignDims.size(); ++i) {
    int64_t innerStaticShape = 1;
    for (int j = alignDims[i] + 1; j < viewType.getRank(); ++j)
      if (viewType.getShape()[j] != ShapedType::kDynamic)
        innerStaticShape *= viewType.getShape()[j];
    if (innerStaticShape % alignBytes[i] != 0) {
      markOp.emitError() << "Alignment cannot be satisfied for "
                         << markOp.getSrc();
      return failure();
    }
  }
  markOp.emitRemark() << "Alignemnt already satisfied for " << markOp.getSrc();
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, memref::ReshapeOp reshapeOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto prevType = reshapeOp.getSource().getType();
  auto postType = reshapeOp.getResult().getType();
  auto mayReassocIdx = getReassociationIndicesForReshape(prevType, postType);
  if (mayReassocIdx.has_value()) {
    if (prevType.getRank() > postType.getRank()) {
      // Treat as memref.collapse_shape
      return propagateAlignInfoByExpand<memref::ReshapeOp>(
          rewriter, reshapeOp, mayReassocIdx.value(), alignDims, alignBytes,
          alignDimAttrName, alignBytesAttrName, true /*isPropagateUp*/);
    } else {
      // Treat as memref.expand_shape
      return propagateAlignInfoByCollapse<memref::ReshapeOp>(
          rewriter, reshapeOp, mayReassocIdx.value(), alignDims, alignBytes,
          alignDimAttrName, alignBytesAttrName, true /*isPropagateUp*/);
    }
  }
  LDBG("Cannot infer alignment before " << reshapeOp.getResult());
  return failure();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, hivm::BitcastOp bitcastOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto [adjustAlignDims, adjustAlignBytes] =
      adjustAlignInfo(bitcastOp, bitcastOp.getSrc(), alignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, bitcastOp.getLoc(), bitcastOp.getSrc(),
                    adjustAlignDims, adjustAlignBytes, alignDimAttrName,
                    alignBytesAttrName);
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, scf::ForOp scfForOp, OpResult result,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto resultIndx = result.getResultNumber();
  assert(scfForOp.getTiedLoopInit(result) != nullptr);
  auto tiedIterArg = scfForOp.getTiedLoopInit(result)->get();
  auto tiedYieldArg = scfForOp.getYieldedValues()[resultIndx];
  auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
      scfForOp.getOperation(), tiedIterArg, alignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, scfForOp.getLoc(), tiedIterArg, adjustAlignDims,
                    adjustAlignBytes, alignDimAttrName, alignBytesAttrName);
  createAlignMarkOp(rewriter, scfForOp.getLoc(), tiedYieldArg, adjustAlignDims,
                    adjustAlignBytes, alignDimAttrName, alignBytesAttrName);
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, scf::ForOp scfForOp,
    BlockArgument blockArgument, ArrayRef<int32_t> alignDims,
    ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto tiedInitArg = scfForOp.getTiedLoopInit(blockArgument)->get();
  auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
      scfForOp.getOperation(), tiedInitArg, alignDims, alignBytes);
  if (adjustAlignDims.empty()) {
    return failure();
  }
  createAlignMarkOp(rewriter, scfForOp.getLoc(), tiedInitArg, adjustAlignDims,
                    adjustAlignBytes, alignDimAttrName, alignBytesAttrName);
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, scf::IfOp scfIfOp, OpResult result,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto resultIndx = result.getResultNumber();
  bool propagateAlign = false;
  if (auto thenYield = scfIfOp.thenYield()) {
    auto tiedYieldArg = thenYield->getOperand(resultIndx);
    auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
        scfIfOp.getOperation(), tiedYieldArg, alignDims, alignBytes);
    if (!adjustAlignDims.empty()) {
      propagateAlign = true;
      createAlignMarkOp(rewriter, scfIfOp.getLoc(), tiedYieldArg,
                        adjustAlignDims, adjustAlignBytes, alignDimAttrName,
                        alignBytesAttrName);
    }
  }

  if (auto elseYield = scfIfOp.elseYield()) {
    auto tiedYieldArg = elseYield->getOperand(resultIndx);
    auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
        scfIfOp.getOperation(), tiedYieldArg, alignDims, alignBytes);
    if (!adjustAlignDims.empty()) {
      propagateAlign = true;
      createAlignMarkOp(rewriter, scfIfOp.getLoc(), tiedYieldArg,
                        adjustAlignDims, adjustAlignBytes, alignDimAttrName,
                        alignBytesAttrName);
    }
  }
  return propagateAlign ? success() : failure();
}

/// Propagate an align request up through an `arith.select` that forwards
/// memrefs.
///
/// `arith.select` carries `AllTypesMatch<["true_value", "false_value",
/// "result"]>`, so an align request that arrives on the result can only ever
/// be satisfied if *both* candidates end up widened to the very same type.
/// Seeding only one of them leaves the join with two different layouts, which
/// the type system rejects; the request then dies at the join and the fallback
/// hands every failing use a private buffer, splitting one logical storage
/// into several. Mirror the `scf::IfOp` overload above and seed both
/// candidates instead. The join itself is resolved on the way down by
/// `propagateSelectOp`.
mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, arith::SelectOp selectOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  // Only memref-forwarding selects take part. A scalar or vector select does
  // not name storage, so marking its operands would be meaningless.
  if (!isa<MemRefType>(selectOp.getResult().getType()))
    return failure();

  // A candidate that cannot be widened at all makes the join unsatisfiable:
  // PropagateAlignUpToRootAllocationPattern rejects marks on block arguments
  // outside an scf.for, so such a candidate keeps its original layout no
  // matter what. Seeding only the other side would produce exactly the
  // mismatched join this overload exists to avoid, so decline the whole join.
  auto isWidenable = [](Value v) {
    auto blockArg = dyn_cast<BlockArgument>(v);
    if (!blockArg)
      return true;
    return isa<scf::ForOp>(blockArg.getOwner()->getParentOp());
  };
  if (!isWidenable(selectOp.getTrueValue()) ||
      !isWidenable(selectOp.getFalseValue()))
    return failure();

  bool propagateAlign = false;
  for (Value candidate : {selectOp.getTrueValue(), selectOp.getFalseValue()}) {
    auto [adjustAlignDims, adjustAlignBytes] = adjustAlignInfo(
        selectOp.getOperation(), candidate, alignDims, alignBytes);
    if (adjustAlignDims.empty())
      continue;
    propagateAlign = true;
    createAlignMarkOp(rewriter, selectOp.getLoc(), candidate, adjustAlignDims,
                      adjustAlignBytes, alignDimAttrName, alignBytesAttrName);
  }
  return propagateAlign ? success() : failure();
}

mlir::LogicalResult processYieldOp(mlir::PatternRewriter &rewriter,
                                   Operation *markedOp,
                                   ArrayRef<int32_t> alignDims,
                                   ArrayRef<int32_t> alignBytes,
                                   const std::string alignDimAttrName,
                                   const std::string alignBytesAttrName) {
  for (Operation *user : markedOp->getUsers()) {
    if (isa<scf::YieldOp>(user)) {
      auto yieldOperands = user->getOperands();
      auto it = std::find(yieldOperands.begin(), yieldOperands.end(),
                          markedOp->getResult(0));
      if (it == yieldOperands.end()) {
        continue;
      }
      unsigned yieldIndex = static_cast<unsigned>(it - yieldOperands.begin());

      auto yieldOp = user;
      Block *yieldBlock = yieldOp->getBlock();
      Operation *parentOp = yieldBlock->getParentOp();
      if (auto forOp = dyn_cast<scf::ForOp>(parentOp)) {
        ValueRange allOperands = forOp.getOperands();
        int iterArgsIdx = 3;
        ValueRange iterArgs = allOperands.drop_front(iterArgsIdx);

        if (!iterArgs.empty()) {
          Value iterArg = iterArgs[yieldIndex];
          createAlignMarkOp(rewriter, iterArg.getLoc(), iterArg, alignDims,
                            alignBytes, alignDimAttrName, alignBytesAttrName);
        } else {
          forOp->emitWarning("No iter_args found");
          return failure();
        }
      } else {
        yieldOp->emitWarning("Parent operation is not a scf::ForOp");
        return failure();
      }
    }
  }
  return success();
}

mlir::LogicalResult propagateAlignUp(
    mlir::PatternRewriter &rewriter, Operation *markedOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  if (utils::isAllocLikeOp(markedOp)) {
    rewriter.modifyOpInPlace(markedOp, [&]() {
      if (!markedOp->hasAttr(alignDimAttrName)) {
        markedOp->setAttr(
            alignDimAttrName,
            DenseI32ArrayAttr::get(rewriter.getContext(), alignDims));
        markedOp->setAttr(
            alignBytesAttrName,
            DenseI32ArrayAttr::get(rewriter.getContext(), alignBytes));
        return;
      }

      auto prevAlignDims =
          markedOp->getAttrOfType<DenseI32ArrayAttr>(alignDimAttrName);
      auto prevAlignBytes =
          markedOp->getAttrOfType<DenseI32ArrayAttr>(alignBytesAttrName);
      assert(prevAlignDims != nullptr);
      assert(prevAlignBytes != nullptr);

      auto [unionAlignDims, unionAlignBytes] =
          unionAlignInfo(prevAlignDims, prevAlignBytes, alignDims, alignBytes);

      markedOp->setAttr(
          alignDimAttrName,
          DenseI32ArrayAttr::get(rewriter.getContext(), unionAlignDims));
      markedOp->setAttr(
          alignBytesAttrName,
          DenseI32ArrayAttr::get(rewriter.getContext(), unionAlignBytes));
    });

    if (!hacc::utils::isRegBasedArch(markedOp->getParentOfType<ModuleOp>()) &&
        failed(processYieldOp(rewriter, markedOp, alignDims, alignBytes,
                              alignDimAttrName, alignBytesAttrName))) {
      return failure();
    }

    return success();
  }
  markedOp->emitWarning("Align mark on unsupported op");
  return failure();
}

/// Push down an UnrealizedConversionCastOp past a SubViewOp.
UnrealizedConversionCastOp
propagateSubViewOp(RewriterBase &rewriter,
                   UnrealizedConversionCastOp conversionOp,
                   memref::SubViewOp op) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);
  auto newSrcMemRefTy = cast<MemRefType>(conversionOp.getOperand(0).getType());
  auto newResultType =
      cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
          op.getType().getShape(), newSrcMemRefTy, op.getMixedOffsets(),
          op.getMixedSizes(), op.getMixedStrides()));
  Value newSubview = rewriter.create<memref::SubViewOp>(
      op.getLoc(), newResultType, conversionOp.getOperand(0),
      op.getMixedOffsets(), op.getMixedSizes(), op.getMixedStrides());
  auto newConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), op.getType(), newSubview);
  rewriter.replaceOp(op, newConversionOp);
  return newConversionOp;
}

[[maybe_unused]] static LogicalResult
handlePropagateFailure(RewriterBase &rewriter,
                       UnrealizedConversionCastOp conversionOp,
                       OpOperand *user) {
  auto loc = conversionOp.getLoc();

  auto src = conversionOp.getInputs()[0];
  auto dst = conversionOp.getOutputs()[0];

  rewriter.setInsertionPoint(user->getOwner());
  auto newDst = utils::createEmptyOp(rewriter, loc, dst);
  rewriter.create<hivm::CopyOp>(loc, TypeRange{}, src, newDst);

  rewriter.modifyOpInPlace(user->getOwner(), [&] { user->set(newDst); });
  return success();
}

/// Push down an UnrealizedConversionCastOp past a CollapseShapeOp.
static FailureOrCastVec
propagateCollapseShapeOp(RewriterBase &rewriter,
                         UnrealizedConversionCastOp conversionOp,
                         memref::CollapseShapeOp op) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);

  auto srcBadTy = dyn_cast<MemRefType>(conversionOp.getOperand(0).getType());
  if (!srcBadTy)
    return UnrealizedCastOpVec{conversionOp};

  auto reassociation = op.getReassociationIndices();

  // TODO: this condition can be rewritten using isGuaranteedCollapsibleStrictly
  // method.
  if (!srcBadTy.getLayout().isIdentity() &&
      !util::isGuaranteedCollapsibleUnStrictly(srcBadTy, reassociation))
    return failure();

  MemRefType collapsedBadTy =
      memref::CollapseShapeOp::computeCollapsedType(srcBadTy, reassociation);

  auto collapsedBadOp = rewriter.create<memref::CollapseShapeOp>(
      op.getLoc(), collapsedBadTy, conversionOp.getOperand(0), reassociation);

  if (collapsedBadTy == op.getResultType()) {
    rewriter.replaceOp(op, collapsedBadOp.getResult());
    return UnrealizedCastOpVec{conversionOp};
  }

  auto newConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), op.getType(), collapsedBadOp.getResult());

  rewriter.replaceOp(op, newConversionOp.getResult(0));
  return UnrealizedCastOpVec{newConversionOp};
}

/// Push down an UnrealizedConversionCastOp past a ExpandShapeOp.
UnrealizedConversionCastOp
propagateExpandShapeOp(RewriterBase &rewriter,
                       UnrealizedConversionCastOp conversionOp,
                       memref::ExpandShapeOp op) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);
  Value newExpand = rewriter.create<memref::ExpandShapeOp>(
      op.getLoc(), op.getResultType().getShape(), conversionOp.getOperand(0),
      op.getReassociationIndices());
  auto newConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), op.getType(), newExpand);
  rewriter.replaceOp(op, newConversionOp);
  return newConversionOp;
}

/// Push down an UnrealizedConversionCastOp past a ReShapeOp.
FailureOrCastVec propagateReshapeOp(RewriterBase &rewriter,
                                    UnrealizedConversionCastOp conversionOp,
                                    memref::ReshapeOp op) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(op);
  auto origSrcTy = op.getSource().getType();
  auto origDstTy = op.getResult().getType();
  auto mayReassocIdx = getReassociationIndicesForReshape(origSrcTy, origDstTy);
  FailureOr<Value> newReshape;
  // Note: reshape can only be applied to Identity-Layout memref
  //       change to collapse_shape / expand_shape
  if (mayReassocIdx.has_value()) {
    if (origSrcTy.getRank() > origDstTy.getRank()) {
      // Treat as memref.collapse_shape
      Value collapse = rewriter.create<memref::CollapseShapeOp>(
          op.getLoc(), conversionOp.getOperand(0), mayReassocIdx.value());
      newReshape = collapse;
    } else {
      // Treat as memref.expand_shape
      Value expand = rewriter.create<memref::ExpandShapeOp>(
          op.getLoc(), origDstTy.getShape(), conversionOp.getOperand(0),
          mayReassocIdx.value());
      newReshape = expand;
    }
  }
  if (failed(newReshape)) {
    LDBG("Failed to propagate aligned memref through reshape");
    return failure();
  }
  auto newConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), op.getType(), newReshape.value());
  rewriter.replaceOp(op, newConversionOp);
  return SmallVector<UnrealizedConversionCastOp>{newConversionOp};
}

/// Push down an UnrealizedConversionCastOp past a CastOp.
FailureOrCastVec propagateCastOp(RewriterBase &rewriter,
                                 UnrealizedConversionCastOp conversionOp,
                                 memref::CastOp castOp) {
  if (llvm::all_of(castOp.getResult().getUsers(),
                   llvm::IsaPred<annotation::MarkOp>)) {
    return FailureOrCastVec(UnrealizedCastOpVec{conversionOp});
  }
  Value newSrc = conversionOp.getOperand(0);
  Type dstType = castOp.getDest().getType();
  if (!memref::CastOp::areCastCompatible({newSrc.getType()}, {dstType})) {
    // Preserve shape refinements while propagating the aligned layout. The
    // original stride constraints describe the pre-alignment buffer.
    auto newSrcType = cast<MemRefType>(newSrc.getType());
    auto resultType = cast<MemRefType>(dstType);
    SmallVector<int64_t> newSrcStrides, resultStrides;
    int64_t newSrcOffset, resultOffset;
    if (failed(utils::getStridesAndOffsetCompat(newSrcType, newSrcStrides,
                                                newSrcOffset)) ||
        failed(utils::getStridesAndOffsetCompat(resultType, resultStrides,
                                                resultOffset)))
      return failure();
    // Translate refinements introduced by an expand within the same
    // reassociation group. The relative strides of expanded dimensions are
    // unchanged when the underlying source stride is padded.
    // Assume the destination's static stride constrains a multiple of a
    // stride in this group, so it scales with the group's base stride. The IR
    // cannot distinguish this from a hardware-mandated absolute stride, which
    // would also be scaled by this translation.
    SmallVector<int64_t> newResultStrides = newSrcStrides;
    auto oldSrcType = cast<MemRefType>(castOp.getSource().getType());
    SmallVector<int64_t> oldSrcStrides;
    int64_t oldSrcOffset;
    if (failed(utils::getStridesAndOffsetCompat(oldSrcType, oldSrcStrides,
                                                oldSrcOffset)))
      return failure();
    if (ShapedType::isDynamic(newSrcOffset) &&
        !ShapedType::isDynamic(resultOffset))
      return failure();
    auto expand = newSrc.getDefiningOp<memref::ExpandShapeOp>();
    for (unsigned i = 0; i < newResultStrides.size(); ++i) {
      if (!ShapedType::isDynamic(resultStrides[i]) &&
          ShapedType::isDynamic(oldSrcStrides[i]) &&
          ShapedType::isDynamic(newSrcStrides[i]) &&
          resultType.getDimSize(i) != 1 && newSrcType.getDimSize(i) != 1) {
        bool translated = false;
        if (expand) {
          for (const auto &group : expand.getReassociationIndices()) {
            if (!llvm::is_contained(group, i))
              continue;
            for (int64_t j : group) {
              if (ShapedType::isDynamic(oldSrcStrides[j]) ||
                  ShapedType::isDynamic(newSrcStrides[j]) ||
                  oldSrcStrides[j] <= 0 || newSrcStrides[j] <= 0 ||
                  resultStrides[i] < 0 ||
                  resultStrides[i] % oldSrcStrides[j] != 0)
                continue;
              int64_t ratio = resultStrides[i] / oldSrcStrides[j];
              if (ratio >
                  std::numeric_limits<int64_t>::max() / newSrcStrides[j])
                return failure();
              newResultStrides[i] = ratio * newSrcStrides[j];
              translated = true;
              break;
            }
          }
        }
        if (!translated)
          return failure();
      }
    }
    auto newResultType =
        MemRefType::get(resultType.getShape(), newSrcType.getElementType(),
                        StridedLayoutAttr::get(rewriter.getContext(),
                                               newSrcOffset, newResultStrides),
                        newSrcType.getMemorySpace());
    if (!memref::CastOp::areCastCompatible({newSrcType}, {newResultType}))
      return FailureOrCastVec{};
    rewriter.setInsertionPoint(castOp);
    Value alignedCast =
        rewriter.create<memref::CastOp>(castOp.getLoc(), newResultType, newSrc);
    auto resultConversion = rewriter.create<UnrealizedConversionCastOp>(
        castOp.getLoc(), dstType, alignedCast);
    rewriter.replaceOp(castOp, resultConversion.getResult(0));
    return UnrealizedCastOpVec{resultConversion};
  }
  rewriter.setInsertionPoint(castOp);
  auto newCast =
      rewriter.create<memref::CastOp>(castOp.getLoc(), dstType, newSrc);
  rewriter.replaceAllUsesWith(castOp.getResult(), newCast.getResult());
  return FailureOrCastVec(UnrealizedCastOpVec{conversionOp});
}

/// Push down an UnrealizedConversionCastOp past a BitcastOp.
FailureOrCastVec propagateBitcastOp(RewriterBase &rewriter,
                                    UnrealizedConversionCastOp conversionOp,
                                    hivm::BitcastOp bitcastOp) {
  // generate new bitcast op according to conversion src operand
  auto conversionSrcMemType =
      cast<MemRefType>(conversionOp.getOperand(0).getType());
  auto bitcastResElemType =
      getElementTypeOrSelf(bitcastOp.getResult().getType());
  auto newBitcastResType = conversionSrcMemType.clone(bitcastResElemType);

  rewriter.setInsertionPoint(bitcastOp);
  auto newBitcastOp = rewriter.create<hivm::BitcastOp>(
      bitcastOp.getLoc(), newBitcastResType, conversionOp.getOperand(0));

  // add conversion op to replace
  auto newConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      bitcastOp.getLoc(), bitcastOp.getType(), newBitcastOp.getResult());
  rewriter.replaceOp(bitcastOp, newConversionOp);

  return SmallVector<UnrealizedConversionCastOp>({newConversionOp});
}

/// Push down an UnrealizedConversionCastOp past a scf ForOp.
FailureOrCastVec propagateScfForOp(RewriterBase &rewriter,
                                   UnrealizedConversionCastOp conversionOp,
                                   scf::ForOp op, unsigned int initIndx) {
  UnrealizedCastOpVec newConversionOps;
  OpBuilder::InsertionGuard g(rewriter);

  // set init value, update iter_arg type and result type
  op.getInitArgsMutable()[initIndx].assign(conversionOp.getOperand(0));
  auto origType = conversionOp.getResult(0).getType();
  auto newType = conversionOp.getOperand(0).getType();

  // Reclaim the yield side's legacy: the plain-init fallback of
  // propagateScfForYieldOp may have installed a dense buffer (a
  // content-preserving copy of an aligned value) as the yielded value.
  // Now that this unification switches the loop types to \p newType, that
  // copy is vestigial when its source already has exactly \p newType:
  // forward the yield to the copy's source and drop the copy and the
  // buffer, so the two boundary unifications do not leave a redundant
  // strided->dense->strided copy round trip (plus an unpadded strided
  // allocation from the residual yield bridge) behind.
  Value yielded = op.getYieldedValues()[initIndx];
  // The yielded value may be a block argument (e.g. the loop's own iter
  // arg), whose getDefiningOp() is null; getDefiningOp<OpTy>() handles
  // that case safely.
  if (auto yieldedAlloc = yielded.getDefiningOp<memref::AllocOp>()) {
    hivm::CopyOp writer = nullptr;
    auto yieldOp = dyn_cast<scf::YieldOp>(op.getBody()->getTerminator());
    bool foreign = false;
    for (Operation *user : yielded.getUsers()) {
      if (auto copyOp = dyn_cast<hivm::CopyOp>(user)) {
        if (copyOp.getDst() == yielded && !writer) {
          writer = copyOp;
          continue;
        }
      }
      if (user == yieldOp)
        continue;
      foreign = true;
    }
    // The fallback installs the copy in the loop body's top-level block,
    // right before the yield. Require the same structure so the forwarding
    // cannot reach into a nested region (where the copy's source might not
    // dominate the yield, or a conditional copy would change semantics).
    if (writer && yieldOp && !foreign &&
        writer->getBlock() == yieldOp->getBlock() &&
        writer.getSrc().getType() == newType && !writer->hasAttr("pad_mode") &&
        !writer->hasAttr("collapse_reassociation") &&
        llvm::all_of(writer.getSrc().getUsers(),
                     [&](Operation *u) { return u == writer; })) {
      LDBG("reclaim yield-side legacy: forward " << writer.getSrc() << " past "
                                                 << yielded);
      rewriter.modifyOpInPlace(
          yieldOp, [&] { yieldOp.setOperand(initIndx, writer.getSrc()); });
      rewriter.eraseOp(writer);
      rewriter.eraseOp(yieldedAlloc);
    }
  }

  op.getRegionIterArg(initIndx).setType(newType);
  op.getResult(initIndx).setType(newType);

  // insert unrealized conversion cast after op result, before yield op and the
  // begin of region for region iter_arg
  rewriter.setInsertionPointAfter(op);
  auto resultConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), origType, op.getResult(initIndx));
  newConversionOps.push_back(resultConversionOp);
  rewriter.replaceAllUsesExcept(op.getResult(initIndx),
                                resultConversionOp.getResult(0),
                                resultConversionOp);

  // insert unrealized conversion cast the begin of region for region iter_arg
  rewriter.setInsertionPointToStart(op.getBody());
  auto iterArgConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), origType, op.getRegionIterArg(initIndx));
  newConversionOps.push_back(iterArgConversionOp);
  rewriter.replaceAllUsesExcept(op.getRegionIterArg(initIndx),
                                iterArgConversionOp.getResult(0),
                                iterArgConversionOp);

  // insert unrealized conversion cast before yield op
  rewriter.setInsertionPoint(op.getBody()->getTerminator());
  auto yieldValues = op.getYieldedValues();
  if (yieldValues[initIndx].getType() != newType) {
    auto yieldValueConversionOp = rewriter.create<UnrealizedConversionCastOp>(
        op.getLoc(), newType, yieldValues[initIndx]);
    auto mutableYieldValues = op.getYieldedValuesMutable();
    assert(mutableYieldValues.has_value());
    mutableYieldValues.value()[initIndx].assign(
        yieldValueConversionOp.getResult(0));
  }

  return newConversionOps;
}

FailureOrCastVec propagateScfForYieldOp(RewriterBase &rewriter,
                                        UnrealizedConversionCastOp conversionOp,
                                        scf::ForOp op,
                                        unsigned int yieldIndex) {
  if (yieldIndex >= op.getNumResults())
    return failure();

  OpBuilder::InsertionGuard g(rewriter);

  auto origType = conversionOp.getResult(0).getType();
  auto newType = conversionOp.getOperand(0).getType();
  if (!isa<MemRefType>(newType))
    return failure();
  if (op.getResult(yieldIndex).getType() != origType ||
      op.getRegionIterArg(yieldIndex).getType() != origType)
    return failure();

  auto regionIterArg = op.getRegionIterArg(yieldIndex);
  if (!regionIterArg.use_empty())
    return failure();

  auto mutableYieldValues = op.getYieldedValuesMutable();
  assert(mutableYieldValues.has_value());

  rewriter.setInsertionPoint(op);
  Value init = op.getInitArgs()[yieldIndex];
  Value newInit = init;
  if (init.getType() != newType) {
    auto initConversion = init.getDefiningOp<UnrealizedConversionCastOp>();
    auto initResult = dyn_cast<OpResult>(init);
    if (initConversion &&
        initConversion->getNumOperands() == initConversion->getNumResults() &&
        initResult) {
      unsigned initResultIndex = initResult.getResultNumber();
      if (initConversion.getOperand(initResultIndex).getType() == newType) {
        newInit = initConversion.getOperand(initResultIndex);
      } else {
        return failure();
      }
    } else {
      // Plain init: keep loop types unchanged and copy the aligned value into a
      // buffer of the original type. Also drop align marks on the init so a
      // later EnableAlignAllocation does not rewrite the loop to strided types.
      auto yieldOp = cast<scf::YieldOp>(op.getBody()->getTerminator());
      rewriter.setInsertionPoint(yieldOp);
      Value aligned = conversionOp.getOperand(0);
      Value plain = conversionOp.getResult(0);
      Value copyDst = utils::createEmptyOp(rewriter, op.getLoc(), plain);
      rewriter.create<hivm::CopyOp>(op.getLoc(), TypeRange{}, aligned, copyDst);
      mutableYieldValues.value()[yieldIndex].assign(copyDst);

      auto stripAlignMarks = [&rewriter](Value v) {
        if (Operation *def = v.getDefiningOp()) {
          def->removeAttr(hivm::StrideAlignDimsAttr::name);
          def->removeAttr(hivm::StrideAlignValueInByteAttr::name);
          def->removeAttr(hivm::AllocAlignDimsAttr::name);
          def->removeAttr(hivm::AllocAlignValueInByteAttr::name);
        }
        for (Operation *user : llvm::make_early_inc_range(v.getUsers())) {
          auto markOp = dyn_cast<annotation::MarkOp>(user);
          if (!markOp)
            continue;
          if (markOp->hasAttr(hivm::StrideAlignDimsAttr::name) ||
              markOp->hasAttr(hivm::AllocAlignDimsAttr::name))
            rewriter.eraseOp(markOp);
        }
      };
      stripAlignMarks(init);
      stripAlignMarks(regionIterArg);
      return UnrealizedCastOpVec{};
    }
  }
  op.getInitArgsMutable()[yieldIndex].assign(newInit);
  op.getRegionIterArg(yieldIndex).setType(newType);
  op.getResult(yieldIndex).setType(newType);

  rewriter.setInsertionPointAfter(op);
  auto resultConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), origType, op.getResult(yieldIndex));
  rewriter.replaceAllUsesExcept(op.getResult(yieldIndex),
                                resultConversionOp.getResult(0),
                                resultConversionOp);

  mutableYieldValues.value()[yieldIndex].assign(conversionOp.getOperand(0));

  return UnrealizedCastOpVec{};
}

std::optional<Value> getConversionSrc(Value v) {
  auto conversionOp = v.getDefiningOp<UnrealizedConversionCastOp>();
  if (conversionOp == nullptr) {
    return std::nullopt;
  }

  return conversionOp->getOperand(0);
}

FailureOrCastVec propagateScfIfOp(RewriterBase &rewriter, scf::IfOp op,
                                  unsigned int yieldIndx) {
  auto thenYieldOp = op.thenYield();
  auto elseYieldOp = op.elseYield();
  assert(thenYieldOp && elseYieldOp);

  auto thenYieldValue = thenYieldOp->getOperand(yieldIndx);
  auto elseYieldValue = elseYieldOp->getOperand(yieldIndx);
  auto thenYieldConversionSrc = getConversionSrc(thenYieldValue);
  auto elseYieldConversionSrc = getConversionSrc(elseYieldValue);
  if (!thenYieldConversionSrc.has_value() ||
      !elseYieldConversionSrc.has_value()) {
    return failure();
  }
  if (thenYieldConversionSrc.value().getType() !=
      elseYieldConversionSrc.value().getType()) {
    return failure();
  }

  // replace yield value by conversion src and modify if result type
  rewriter.modifyOpInPlace(thenYieldOp, [&]() {
    thenYieldOp.setOperand(yieldIndx, thenYieldConversionSrc.value());
  });
  rewriter.modifyOpInPlace(elseYieldOp, [&]() {
    elseYieldOp.setOperand(yieldIndx, elseYieldConversionSrc.value());
  });

  auto ifResult = op->getResult(yieldIndx);
  auto ifResultOrigType = ifResult.getType();
  auto ifResultNewType = thenYieldConversionSrc.value().getType();
  ifResult.setType(ifResultNewType);

  // insert conversion of if result from modified type to original type
  // and replace original if result by conversion result
  rewriter.setInsertionPointAfter(op);
  auto resultConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), ifResultOrigType, ifResult);
  rewriter.replaceAllUsesExcept(ifResult, resultConversionOp.getResult(0),
                                resultConversionOp);
  return UnrealizedCastOpVec{resultConversionOp};
}

/// Push down an UnrealizedConversionCastOp past an `arith.select` that
/// forwards memrefs.
///
/// A select is a type-equality join: `AllTypesMatch<["true_value",
/// "false_value", "result"]>`. It can therefore adopt the widened type only
/// when *every* candidate already carries a conversion cast back from the very
/// same widened type. When that holds, unwrap all candidates, retype the
/// result, and re-wrap the result so propagation continues past the select.
///
/// Returning failure is the expected transient state while sibling candidates
/// are still being rewritten: allocations are widened one at a time, so the
/// first candidate reaches this join while the second is still a plain buffer.
/// `retryDeferredPropagation` re-attempts the join after every allocation has
/// had its turn, which is what turns that transient mismatch into a success
/// instead of a permanent give-up.
FailureOrCastVec propagateSelectOp(RewriterBase &rewriter, arith::SelectOp op) {
  auto origType = op.getResult().getType();
  if (!isa<MemRefType>(origType))
    return failure();

  SmallVector<Value, 2> widenedCandidates;
  Type widenedType;
  for (Value candidate : {op.getTrueValue(), op.getFalseValue()}) {
    std::optional<Value> widened = getConversionSrc(candidate);
    if (!widened.has_value())
      return failure();
    if (widenedType && widened->getType() != widenedType)
      return failure();
    widenedType = widened->getType();
    widenedCandidates.push_back(*widened);
  }
  assert(widenedCandidates.size() == 2 && widenedType &&
         "both select candidates must resolve to the same widened type");

  rewriter.modifyOpInPlace(op, [&]() {
    op.getTrueValueMutable().assign(widenedCandidates[0]);
    op.getFalseValueMutable().assign(widenedCandidates[1]);
    op.getResult().setType(widenedType);
  });

  // Insert a conversion of the select result back to the original type and
  // replace the original uses, so the cast keeps travelling downstream.
  rewriter.setInsertionPointAfter(op);
  auto resultConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      op.getLoc(), origType, op.getResult());
  rewriter.replaceAllUsesExcept(op.getResult(), resultConversionOp.getResult(0),
                                resultConversionOp);
  return UnrealizedCastOpVec{resultConversionOp};
}

/// Push down an UnrealizedConversionCastOp past a YieldOp.
FailureOrCastVec propagateYieldOp(RewriterBase &rewriter,
                                  UnrealizedConversionCastOp conversionOp,
                                  scf::YieldOp yieldOp,
                                  unsigned int yieldIndex) {
  auto *yieldParentOp = yieldOp->getBlock()->getParentOp();
  if (auto ifOp = dyn_cast_if_present<scf::IfOp>(yieldParentOp)) {
    return propagateScfIfOp(rewriter, ifOp, yieldIndex);
  }
  if (auto forOp = dyn_cast_if_present<scf::ForOp>(yieldParentOp)) {
    return propagateScfForYieldOp(rewriter, conversionOp, forOp, yieldIndex);
  }
  // TODO: need to support whileOp better in strideAlign case
  if (auto ifOp = dyn_cast_if_present<scf::WhileOp>(yieldParentOp)) {
    return failure();
  }
  return UnrealizedCastOpVec{};
}

/// Push down an UnrealizedConversionCastOp past a scope::ReturnOp.
/// This updates the parent scope::ScopeOp result type and inserts
/// a conversion cast after the scope result to cast back to original type.
FailureOrCastVec propagateScopeReturnOp(RewriterBase &rewriter,
                                        UnrealizedConversionCastOp conversionOp,
                                        scope::ReturnOp returnOp,
                                        unsigned int operandIndex) {
  LDBG("propagate unrealized conversion cast down scope.return op : "
       << *returnOp);
  auto scopeOp = cast<scope::ScopeOp>(returnOp->getParentOp());

  // Replace scope.return operand with conversion input (aligned type)
  auto alignedValue = conversionOp.getInputs()[0];
  auto alignedType = alignedValue.getType();
  auto origType = conversionOp.getResult(0).getType();

  rewriter.modifyOpInPlace(
      returnOp, [&]() { returnOp.setOperand(operandIndex, alignedValue); });

  // Update scope.scope result type to aligned type
  auto scopeResult = scopeOp.getResult(operandIndex);
  scopeResult.setType(alignedType);

  // Insert conversion cast after scope.scope result to cast back to original
  // type
  rewriter.setInsertionPointAfter(scopeOp);
  auto resultConversionOp = rewriter.create<UnrealizedConversionCastOp>(
      scopeOp.getLoc(), origType, scopeResult);
  rewriter.replaceAllUsesExcept(scopeResult, resultConversionOp.getResult(0),
                                resultConversionOp);

  return UnrealizedCastOpVec{resultConversionOp};
}

/// Push down an UnrealizedConversionCastOp past a UnrealizedConversionCastOp.
FailureOrCastVec
propagateUnrealizedConversionCastOp(RewriterBase &rewriter,
                                    UnrealizedConversionCastOp producer,
                                    UnrealizedConversionCastOp consumer) {
  LDBG("propagate unrealized conversion cast down unrealized conversion cast "
       "op : "
       << *consumer);
  // Producer: %cast  = unrealized_conversion %src  : A to B
  // Consumer: %dst   = unrealized_conversion %cast : B to A
  // Directly replace the use of `%dst` with `%src`
  if (producer.getInputs().getType() == consumer.getOutputs().getType()) {
    for (auto [src, dst] :
         llvm::zip_equal(producer.getInputs(), consumer.getOutputs()))
      rewriter.replaceAllUsesWith(dst, src);
    return UnrealizedCastOpVec{};
  }
  return FailureOrCastVec{};
}

FailureOrCastVec propagateDefaultOp(RewriterBase &rewriter,
                                    UnrealizedConversionCastOp conversionOp,
                                    Operation *op, Operation *user) {
  LDBG("propagate unrealized conversion cast down default op : " << *op);
  // Skip any ops that produce MemRef result or have MemRef
  // region block arguments. These may need special handling
  // (e.g., scf.for).
  if (llvm::any_of(user->getResultTypes(),
                   [](Type t) { return isa<MemRefType>(t); })) {
    LDBG("Cannot replace uses of memref for memref-producing "
         "operation");
    return FailureOrCastVec{};
  }
  if (llvm::any_of(user->getRegions(), [](Region &r) {
        return llvm::any_of(r.getArguments(), [](BlockArgument bbArg) {
          return isa<MemRefType>(bbArg.getType());
        });
      })) {
    LDBG("Cannot replace uses of memref as block arguments");
    return FailureOrCastVec{};
  }
  rewriter.modifyOpInPlace(op, [&]() {
    op->replaceUsesOfWith(conversionOp.getOutputs()[0],
                          conversionOp.getInputs()[0]);
  });
  // No new conversion, return the original conversion
  return UnrealizedCastOpVec{conversionOp};
}

/// Propagate aligned memref types through func.call into the callee (VF).
FailureOrCastVec propagateFuncCallOp(RewriterBase &rewriter,
                                     UnrealizedConversionCastOp conversionOp,
                                     func::CallOp callOp) {
  OpBuilder::InsertionGuard g(rewriter);
  ModuleOp module = callOp->getParentOfType<ModuleOp>();
  SymbolTable symtab(module);
  auto callee = symtab.lookup<func::FuncOp>(callOp.getCallee());
  // External callees cannot accept a propagated layout. Leave the call
  // unchanged so failure materialization preserves its declared interface.
  if (!callee || callee.isExternal())
    return FailureOrCastVec{};

  std::optional<unsigned> argIdx;
  for (auto [idx, opr] : llvm::enumerate(callOp.getArgOperands())) {
    Operation *definingOp = opr.getDefiningOp();
    if (definingOp == conversionOp) {
      argIdx = idx;
      break;
    }
  }
  if (!argIdx.has_value())
    return FailureOrCastVec{};

  rewriter.modifyOpInPlace(callOp, [&]() {
    callOp->setOperand(argIdx.value(), conversionOp.getInputs()[0]);
  });

  llvm::SmallVector<Type> newInputTypes;
  llvm::SmallVector<Type> newResultTypes;
  newInputTypes.append(callOp.getOperandTypes().begin(),
                       callOp.getOperandTypes().end());
  newResultTypes.append(callOp.getResultTypes().begin(),
                        callOp.getResultTypes().end());

  FunctionType oldType = callee.getFunctionType();
  FunctionType newType =
      rewriter.getFunctionType(newInputTypes, newResultTypes);
  callee.setType(newType);

  assert(!callee.empty() && "VF should not be empty");
  Block &entryBlock = callee.getBody().front();
  mlir::Location loc = entryBlock.front().getLoc();

  for (unsigned i = 0; i < callee.getNumArguments(); ++i) {
    BlockArgument arg = entryBlock.getArgument(i);
    arg.setType(newInputTypes[i]);
  }

  rewriter.setInsertionPointToStart(&callee.getFunctionBody().front());
  UnrealizedCastOpVec unrealizedConversions;
  auto initConversion = rewriter.create<UnrealizedConversionCastOp>(
      loc, oldType.getInput(argIdx.value()),
      callee.getArgument(argIdx.value()));
  unrealizedConversions.push_back(initConversion);
  rewriter.replaceAllUsesExcept(callee.getArgument(argIdx.value()),
                                initConversion.getResult(0), initConversion);

  for (int i = 0; i < static_cast<int>(unrealizedConversions.size()); ++i) {
    UnrealizedConversionCastOp conversion = unrealizedConversions[i];
    SmallVector<Operation *> users = llvm::to_vector(conversion->getUsers());
    for (Operation *user : users) {
      auto res =
          TypeSwitch<Operation *, FailureOrCastVec>(user)
              .Case([&](memref::SubViewOp subviewOp) {
                auto res = propagateSubViewOp(rewriter, conversion, subviewOp);
                return UnrealizedCastOpVec{res};
              })
              .Case([&](memref::ExpandShapeOp expandOp) {
                auto res =
                    propagateExpandShapeOp(rewriter, conversion, expandOp);
                return UnrealizedCastOpVec{res};
              })
              .Default([&](Operation *op) {
                return propagateDefaultOp(rewriter, conversion, op, user);
              });
      if (failed(res))
        return FailureOrCastVec{};
      for (auto newOp : res.value()) {
        if (newOp != conversion)
          unrealizedConversions.push_back(newOp);
      }
    }
  }

  for (auto op : unrealizedConversions)
    if (op->getUses().empty())
      rewriter.eraseOp(op);

  return UnrealizedCastOpVec{conversionOp};
}

mlir::LogicalResult propagateAlignUpFromResult(
    mlir::PatternRewriter &rewriter, OpResult result, annotation::MarkOp markOp,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName = hivm::StrideAlignDimsAttr::name.str(),
    std::string alignBytesAttrName =
        hivm::StrideAlignValueInByteAttr::name.str()) {
  auto *defOp = result.getDefiningOp();
  assert(defOp);
  return TypeSwitch<Operation *, LogicalResult>(defOp)
      .Case([&](memref::CastOp castOp) {
        return propagateAlignUp(rewriter, castOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      })
      .Case([&](memref::SubViewOp subviewOp) {
        return propagateAlignUp(rewriter, subviewOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      })
      .Case([&](memref::ViewOp viewOp) {
        return propagateAlignUp(rewriter, markOp, viewOp, alignDims,
                                alignBytes);
      })
      .Case([&](memref::CollapseShapeOp collapseOp) {
        return propagateAlignInfoByExpand<memref::CollapseShapeOp>(
            rewriter, collapseOp, collapseOp.getReassociationIndices(),
            alignDims, alignBytes, alignDimAttrName, alignBytesAttrName,
            true /*isPropagateUp*/);
      })
      .Case([&](memref::ExpandShapeOp expandOp) {
        return propagateAlignInfoByCollapse<memref::ExpandShapeOp>(
            rewriter, expandOp, expandOp.getReassociationIndices(), alignDims,
            alignBytes, alignDimAttrName, alignBytesAttrName,
            true /*isPropagateUp*/);
      })
      .Case([&](memref::ReshapeOp reshapeOp) {
        return propagateAlignUp(rewriter, reshapeOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      })
      .Case([&](hivm::BitcastOp bitcastOp) {
        return propagateAlignUp(rewriter, bitcastOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      })
      .Case([&](scf::ForOp scfForOp) {
        return propagateAlignUp(rewriter, scfForOp, result, alignDims,
                                alignBytes, alignDimAttrName,
                                alignBytesAttrName);
      })
      .Case([&](scf::IfOp scfIfOp) {
        return propagateAlignUp(rewriter, scfIfOp, result, alignDims,
                                alignBytes, alignDimAttrName,
                                alignBytesAttrName);
      })
      .Case([&](arith::SelectOp selectOp) {
        return propagateAlignUp(rewriter, selectOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      })
      .Default([&](Operation *markedOp) {
        return propagateAlignUp(rewriter, markedOp, alignDims, alignBytes,
                                alignDimAttrName, alignBytesAttrName);
      });
}

} // namespace

void util::AlignInfo::dump() { hivm::dump(alignDims, alignBytes, DEBUG_TYPE); }

bool util::AlignInfo::operator==(const AlignInfo &other) {
  if (this->alignDims.size() != other.alignDims.size()) {
    return false;
  }

  for (size_t i = 0; i < this->alignDims.size(); i++) {
    if (this->alignDims[i] != other.alignDims[i]) {
      return false;
    }
    if (this->alignBytes[i] != other.alignBytes[i]) {
      return false;
    }
  }

  return true;
}

bool util::AlignInfo::operator!=(const AlignInfo &other) {
  return !(*this == other);
}

/// Follow aliases / marks to recover a tightly-coupled buffer id, if any.
static std::optional<int32_t> getTightlyCoupledBufferId(Value value) {
  SmallVector<Value> worklist{value};
  llvm::SmallPtrSet<Value, 8> visited;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;

    if (auto maybeMarkOp = utils::getAnnotateOpWithAttr(
            cur, hivm::HIVMTightlyCoupledBufferAttr::name)) {
      auto attr = (*maybeMarkOp)
                      ->getAttrOfType<hivm::HIVMTightlyCoupledBufferAttr>(
                          hivm::HIVMTightlyCoupledBufferAttr::name);
      if (attr && attr.getId().has_value())
        return attr.getId().value();
    }

    if (auto *defOp = cur.getDefiningOp()) {
      if (isa<ViewLikeOpInterface, memref::CastOp>(defOp))
        worklist.push_back(defOp->getOperand(0));
    }
  }
  return std::nullopt;
}

static bool mayWriteThroughFuncArg(Value mem, DenseSet<Value> &visited) {
  if (!visited.insert(mem).second)
    return false;

  for (OpOperand &use : mem.getUses()) {
    Operation *user = use.getOwner();
    if (isa<ViewLikeOpInterface>(user)) {
      for (Value result : user->getResults()) {
        if (mayWriteThroughFuncArg(result, visited))
          return true;
      }
      continue;
    }

    if (auto callOp = dyn_cast<func::CallOp>(user)) {
      auto callee = utils::getCalledFunction<func::FuncOp>(callOp);
      unsigned argIdx = use.getOperandNumber();
      // Be conservative for unresolved/external calls because their memory
      // effects are unavailable to this analysis.
      if (!callee || callee.isExternal() || argIdx >= callee.getNumArguments())
        return true;
      if (mayWriteThroughFuncArg(callee.getArgument(argIdx), visited))
        return true;
      continue;
    }

    if (auto memOp = dyn_cast<MemoryEffectOpInterface>(user)) {
      if (isa<annotation::MarkOp>(user))
        continue;
      SmallVector<MemoryEffects::EffectInstance> effects;
      memOp.getEffectsOnValue(mem, effects);
      if (llvm::any_of(effects, [](const auto &effect) {
            return isa<MemoryEffects::Write>(effect.getEffect());
          }))
        return true;
    }
  }
  return false;
}

static bool callOperandMayBeWritten(func::CallOp callOp,
                                    unsigned operandNumber) {
  auto callee = utils::getCalledFunction<func::FuncOp>(callOp);
  if (!callee || callee.isExternal() ||
      operandNumber >= callee.getNumArguments())
    return true;
  DenseSet<Value> visited;
  return mayWriteThroughFuncArg(callee.getArgument(operandNumber), visited);
}

/// Collect the values through which `use` forwards the storage it names.
///
/// Some ops hand a memref on without touching it: `arith.select` picks one of
/// its operands, and a region op carries a value in through an init operand
/// and out through the matching result. A write through what comes out is a
/// write through what went in, but these ops are neither view-like nor do they
/// report a memory effect on the operand, so findWriteOp would otherwise stop
/// here and the write would stay invisible.
///
/// A select only *may* forward this particular operand, so the writes found
/// past it are may-writes. That is the safe direction for the fallback: the
/// copy it inserts is a value no-op when the write went to the other operand,
/// because the shared buffer still holds what the seed copy put there.
static void collectForwardedStorage(OpOperand &use,
                                    SmallVectorImpl<Value> &forwarded) {
  Operation *user = use.getOwner();
  if (isa<arith::SelectOp>(user)) {
    forwarded.append(user->getResults().begin(), user->getResults().end());
    return;
  }
  if (auto forOp = dyn_cast<scf::ForOp>(user)) {
    OpResult tied = forOp.getTiedLoopResult(&use);
    if (!tied)
      return;
    forwarded.push_back(tied);
    forwarded.push_back(forOp.getRegionIterArg(tied.getResultNumber()));
    return;
  }
  if (isa<scf::YieldOp, scope::ReturnOp>(user)) {
    Operation *parent = user->getParentOp();
    if (parent && use.getOperandNumber() < parent->getNumResults())
      forwarded.push_back(parent->getResult(use.getOperandNumber()));
    return;
  }
}

static void findWriteOp(Value mem, SmallVector<Operation *> &writeOps) {
  SmallVector<Value, 8> worklist;
  // Forwarding through scf.for is cyclic (init -> iter arg -> yield -> result),
  // so the walk needs a visited set to terminate.
  DenseSet<Value> visited;
  // One copy per write, not one per path that reaches it.
  DenseSet<Operation *> recorded;
  auto record = [&recorded, &writeOps](Operation *op) {
    if (recorded.insert(op).second)
      writeOps.push_back(op);
  };
  worklist.push_back(mem);
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<ViewLikeOpInterface>(user)) {
        for (Value r : user->getResults())
          worklist.push_back(r);
        continue;
      }
      SmallVector<Value, 2> forwarded;
      collectForwardedStorage(use, forwarded);
      if (!forwarded.empty()) {
        worklist.append(forwarded.begin(), forwarded.end());
        continue;
      }
      if (auto callOp = dyn_cast<func::CallOp>(user)) {
        if (callOperandMayBeWritten(callOp, use.getOperandNumber()))
          record(user);
        continue;
      }
      if (auto memOp = dyn_cast<MemoryEffectOpInterface>(user)) {
        if (isa<annotation::MarkOp>(user))
          continue;
        SmallVector<MemoryEffects::EffectInstance> effects;
        memOp.getEffectsOnValue(v, effects);
        for (auto &e : effects) {
          if (isa<MemoryEffects::Write>(e.getEffect()))
            record(user);
        }
      }
    }
  }

  Operation *memOp = mem.getDefiningOp();
  if (!memOp)
    return;
  if (auto tightlyCoupledBufferId = getTightlyCoupledBufferId(mem)) {
    SmallVector<hivm::SyncBlockSetOp> producerSyncSets;
    if (auto moduleOp = memOp->getParentOfType<ModuleOp>()) {
      moduleOp.walk([tightlyCoupledBufferId,
                     &producerSyncSets](hivm::FixpipeOp fixpipeOp) {
        auto producerBufferId = getTightlyCoupledBufferId(fixpipeOp.getDst());
        if (!producerBufferId.has_value() ||
            producerBufferId.value() != tightlyCoupledBufferId.value())
          return;

        for (Operation *op = fixpipeOp->getNextNode(); op != nullptr;
             op = op->getNextNode()) {
          if (auto setOp = dyn_cast<hivm::SyncBlockSetOp>(op)) {
            producerSyncSets.push_back(setOp);
            return;
          }
          if (op->hasTrait<OpTrait::IsTerminator>())
            return;
        }
      });
    }

    for (Operation *op = memOp->getNextNode(); op != nullptr;
         op = op->getNextNode()) {
      if (auto waitOp = dyn_cast<hivm::SyncBlockWaitOp>(op)) {
        bool matchingWait = llvm::any_of(
            producerSyncSets, [&waitOp](hivm::SyncBlockSetOp setOp) {
              return setOp.getTpipeAttr() == waitOp.getTpipeAttr() &&
                     setOp.getPipeAttr() == waitOp.getPipeAttr() &&
                     setOp.getStaticFlagId() == waitOp.getStaticFlagId() &&
                     setOp.getDynamicFlagId() == waitOp.getDynamicFlagId();
            });
        if (matchingWait) {
          record(op);
          break;
        }
      }

      if (op->hasTrait<OpTrait::IsTerminator>() ||
          isa<hivm::SyncBlockSetOp, hivm::SyncIntraBlockSetOp>(op))
        break;
    }
  }
}

static bool hasSupportedFallbackLayout(Value value) {
  auto type = dyn_cast<MemRefType>(value.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!type || failed(utils::getStridesAndOffsetCompat(type, strides, offset)))
    return false;
  return (ShapedType::isDynamic(offset) || offset >= 0) &&
         llvm::all_of(strides, [](int64_t stride) {
           return ShapedType::isDynamic(stride) || stride > 0;
         });
}

// Choose a concrete layout for fresh storage at a fixed consumer interface.
// Dynamic layout entries are free parameters of this allocation, not metadata
// recovered from dst. Preserve static entries and choose dynamic strides from
// the storage span of the inner dimensions.
// Cast refinements must be translated instead of materialized here.
static Value createFallbackBuffer(RewriterBase &rewriter, Location loc,
                                  Value dst) {
  auto type = cast<MemRefType>(dst.getType());
  auto layout = dyn_cast<StridedLayoutAttr>(type.getLayout());
  if (!layout || (llvm::none_of(layout.getStrides(), ShapedType::isDynamic) &&
                  !ShapedType::isDynamic(layout.getOffset())))
    return utils::createEmptyOp(rewriter, loc, dst);

  // Keep all extents for stride calculation, but pass only dynamic extents as
  // allocation size operands. These dim queries are later redirected to the
  // aligned source by handlePropagateFailure.
  SmallVector<Value> sizes, dynamicSizes;
  for (auto [i, size] : llvm::enumerate(type.getShape())) {
    Value value;
    if (ShapedType::isDynamic(size)) {
      value = rewriter.create<memref::DimOp>(loc, dst, i);
      dynamicSizes.push_back(value);
    } else {
      value = rewriter.create<arith::ConstantIndexOp>(loc, size);
    }
    sizes.push_back(value);
  }

  SmallVector<Value> strides(type.getRank());
  // span is one plus the largest element offset covered by the dimensions
  // already visited. Use it as the stride of a dynamic enclosing dimension;
  // static strides remain constraints imposed by the consumer's type.
  Value span = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  for (int64_t i = type.getRank() - 1; i >= 0; --i) {
    int64_t stride = layout.getStrides()[i];
    strides[i] = ShapedType::isDynamic(stride)
                     ? span
                     : rewriter.create<arith::ConstantIndexOp>(loc, stride);
    // A zero extent still needs a nonzero stride for enclosing dimensions.
    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value extent = rewriter.createOrFold<arith::MaxUIOp>(loc, sizes[i], one);
    Value count = rewriter.createOrFold<arith::SubIOp>(loc, extent, one);
    Value distance =
        rewriter.createOrFold<arith::MulIOp>(loc, strides[i], count);
    span = rewriter.createOrFold<arith::AddIOp>(loc, span, distance);
  }
  // StridedLayoutAttr allocation symbols are ordered as the dynamic offset,
  // followed by dynamic strides in dimension order. Fresh storage can start at
  // offset zero when the consumer does not require a static offset.
  SmallVector<Value> symbols;
  if (ShapedType::isDynamic(layout.getOffset()))
    symbols.push_back(rewriter.create<arith::ConstantIndexOp>(loc, 0));
  for (auto [stride, value] : llvm::zip(layout.getStrides(), strides))
    if (ShapedType::isDynamic(stride))
      symbols.push_back(value);
  return rewriter.create<memref::AllocOp>(loc, type, dynamicSizes, symbols);
}

// Project nested uses onto a block. Stop at the enclosing operation rather
// than entering one arm of a branch or repeating the copy in a loop.
static Operation *firstUseInBlock(Block &block, ArrayRef<OpOperand *> uses) {
  Operation *first = block.getTerminator();
  for (OpOperand *use : uses) {
    Operation *user = block.findAncestorOpInBlock(*use->getOwner());
    if (!user)
      return nullptr;
    if (user->isBeforeInBlock(first))
      first = user;
  }
  return first;
}

// Keep a single seed for views in a common scope. A copy at the top level of
// a preload loop would be cloned for every mapping, outside the stage guard.
// Separate preload stages need their own read of the corresponding source
// slot, but views within a stage must still share the same initialized buffer.
static SmallVector<Operation *>
getFallbackSeedPoints(Operation *anchor, ArrayRef<OpOperand *> uses) {
  while (auto scopeOp = dyn_cast<scope::ScopeOp>(anchor)) {
    auto *first = firstUseInBlock(scopeOp.getRegion().front(), uses);
    if (!first)
      break;
    anchor = first;
  }

  if (!isa<scope::ScopeOp>(anchor) || !anchor->hasAttr(PreloadNumAttr::name))
    return {anchor};

  llvm::MapVector<Operation *, SmallVector<OpOperand *>> stages;
  for (OpOperand *use : uses) {
    auto *stage = anchor->getBlock()->findAncestorOpInBlock(*use->getOwner());
    if (!isa_and_nonnull<scope::ScopeOp>(stage) ||
        !stage->hasAttr(PreloadNumAttr::name))
      return {anchor};
    stages[stage].push_back(use);
  }

  SmallVector<Operation *> points;
  for (auto &[stage, stageUses] : stages)
    points.push_back(firstUseInBlock(stage->getRegion(0).front(), stageUses));
  return points;
}

LogicalResult mlir::hivm::handlePropagateFailure(RewriterBase &rewriter,
                                                 func::FuncOp &funcOp) {
  bool unsupported = false;
  funcOp->walk([&](UnrealizedConversionCastOp conversion) {
    if (!conversion->hasAttr(propagateFailureName))
      return WalkResult::skip();

    // The cast result is one buffer. Its users are views (collapse, subview),
    // not independent snapshots. A private alloc per user copies the aligned
    // source at each view, so a later write through one view never reaches the
    // readers of another view.
    SmallVector<OpOperand *> failedUses;
    for (OpOperand &use : conversion->getUses()) {
      if (use.getOwner()->hasAttr(propagateFailureName))
        failedUses.push_back(&use);
    }
    if (failedUses.empty())
      return WalkResult::advance();

    Location loc = conversion.getLoc();
    Value src = conversion.getInputs()[0];
    Value dst = conversion.getOutputs()[0];
    // Conservatively refuse failed casts rather than materialize an unaligned
    // cast operand. An allocatable layout alone does not establish that the
    // cast's refinements have been preserved through alignment. Unit-dimension
    // stride refinements are handled during cast propagation; other failures
    // remain unsupported here.
    for (OpOperand *use : failedUses) {
      if (isa<memref::CastOp>(use->getOwner())) {
        use->getOwner()->emitError(
            "cannot translate aligned layout refinement; "
            "refusing to materialize an unaligned cast operand");
        unsupported = true;
        return WalkResult::advance();
      }
    }
    // Fallback allocation and copy lowering currently support positive
    // strided layouts only. In particular, choosing zero for an unknown
    // offset cannot make a negative-stride allocation safe.
    if (!hasSupportedFallbackLayout(src) || !hasSupportedFallbackLayout(dst)) {
      conversion.emitError("cannot materialize stride-alignment fallback: "
                           "requires positive strided layouts and nonnegative "
                           "static offsets");
      unsupported = true;
      return WalkResult::advance();
    }
    // Delay the shared allocation within the cast's block, before every
    // failing use or the enclosing operation that contains it.
    Block *block = conversion->getBlock();
    Operation *allocBefore = firstUseInBlock(*block, failedUses);
    if (!allocBefore)
      allocBefore = conversion;
    rewriter.setInsertionPoint(allocBefore);
    Value shared = createFallbackBuffer(rewriter, loc, dst);

    // Dominance makes the buffer referable here; it does not make the data
    // readable here. A write to `src` that this pass can see is paired with a
    // refresh copy below, which covers a seed taken before it. A
    // tightly-coupled buffer is written by the other core, from a function
    // this walk never enters, and the only handle on that write is the
    // completion handshake - which findWriteOp matches by scanning a single
    // block linearly, so a producer completing inside a loop or a nested
    // branch leaves no refresh behind. Seed such a buffer at the consumption
    // point instead, where the program itself already orders the read after
    // the write.
    SmallVector<Operation *> seedCopies;
    auto seedBefore = [&](Operation *anchor) {
      rewriter.setInsertionPoint(anchor);
      seedCopies.push_back(
          rewriter.create<hivm::CopyOp>(loc, TypeRange{}, src, shared));
    };
    bool isTCB = getTightlyCoupledBufferId(src).has_value();
    if (!isTCB) {
      for (Operation *point : getFallbackSeedPoints(allocBefore, failedUses))
        seedBefore(point);
    } else {
      // One seed per failing op, not per failing operand: an op that names the
      // cast result twice needs one copy in front of it.
      DenseSet<Operation *> seeded;
      for (OpOperand *use : failedUses) {
        if (seeded.insert(use->getOwner()).second)
          seedBefore(use->getOwner());
      }
    }
    for (OpOperand *use : failedUses)
      rewriter.modifyOpInPlace(use->getOwner(),
                               [use, shared] { use->set(shared); });

    // Find writes after retargeting. findWriteOp does not look through the
    // cast, so a load or fill is visible only once it uses `shared`.
    SmallVector<Operation *> writeShared;
    findWriteOp(shared, writeShared);
    SmallVector<Operation *> writeSrc;
    findWriteOp(src, writeSrc);
    DominanceInfo domInfo(seedCopies.front());
    // A write needs a copy once it can follow a seed. With one seed per
    // consumption point, any one of them reaching the write is enough.
    auto followsASeed = [&](Operation *writeOp) {
      return llvm::any_of(seedCopies, [&](Operation *seed) {
        // A scope executes exactly once, but its internal operations do not
        // dominate a later write through a returned view. Look through just
        // the scope boundaries crossed by the ordinary seed.
        while (!isTCB && seed->getBlock() != block &&
               !seed->getParentOp()->isProperAncestor(writeOp))
          seed = seed->getParentOp();
        return domInfo.properlyDominates(seed, writeOp);
      });
    };
    for (Operation *writeOp : writeShared) {
      if (llvm::is_contained(seedCopies, writeOp) || !followsASeed(writeOp))
        continue;
      rewriter.setInsertionPointAfter(writeOp);
      rewriter.create<hivm::CopyOp>(loc, TypeRange{}, shared, src);
    }
    for (Operation *writeOp : writeSrc) {
      if (!followsASeed(writeOp))
        continue;
      rewriter.setInsertionPointAfter(writeOp);
      rewriter.create<hivm::CopyOp>(loc, TypeRange{}, src, shared);
    }
    // Include dimension queries introduced by all fallback allocations. Move
    // only the current use; no outer iterator remains on this use-list.
    for (OpOperand &use : make_early_inc_range(dst.getUses()))
      if (auto dim = dyn_cast<memref::DimOp>(use.getOwner()))
        rewriter.modifyOpInPlace(dim,
                                 [&] { dim.getSourceMutable().assign(src); });
    if (conversion->use_empty())
      rewriter.eraseOp(conversion);
    return WalkResult::advance();
  });
  funcOp->walk([&](Operation *op) {
    if (op->hasAttr(propagateFailureName))
      op->removeAttr(propagateFailureName);
    return WalkResult::advance();
  });
  return failure(unsupported);
}

LogicalResult
mlir::hivm::materializeRemainingStaticUBLayoutCasts(RewriterBase &rewriter,
                                                    func::FuncOp funcOp) {
  SmallVector<UnrealizedConversionCastOp> conversions;
  funcOp.walk([&](UnrealizedConversionCastOp conversion) {
    conversions.push_back(conversion);
  });

  for (UnrealizedConversionCastOp conversion : conversions) {
    if (conversion->use_empty()) {
      rewriter.eraseOp(conversion);
      continue;
    }
    if (conversion.getInputs().size() != 1 ||
        conversion.getOutputs().size() != 1)
      continue;
    Value src = conversion.getInputs()[0];
    Value dst = conversion.getOutputs()[0];
    auto srcType = dyn_cast<MemRefType>(src.getType());
    auto dstType = dyn_cast<MemRefType>(dst.getType());
    if (!srcType || !dstType)
      continue;
    auto srcSpace =
        dyn_cast_or_null<hivm::AddressSpaceAttr>(srcType.getMemorySpace());
    auto dstSpace =
        dyn_cast_or_null<hivm::AddressSpaceAttr>(dstType.getMemorySpace());
    [[maybe_unused]] auto srcLayout =
        dyn_cast<StridedLayoutAttr>(srcType.getLayout());
    assert(!srcType.getElementType().isInteger(1) &&
           "PropagateAlignUtil: i1 type is not supported");
    if (!srcSpace || !dstSpace ||
        srcSpace.getAddressSpace() != hivm::AddressSpace::UB ||
        dstSpace.getAddressSpace() != hivm::AddressSpace::UB ||
        srcType.getShape() != dstType.getShape() ||
        srcType.getElementType() != dstType.getElementType() ||
        !srcType.hasStaticShape())
      continue;

    rewriter.setInsertionPoint(conversion);
    if (!hasSupportedFallbackLayout(src) || !hasSupportedFallbackLayout(dst)) {
      conversion.emitError("cannot materialize stride-alignment fallback: "
                           "requires positive strided layouts and nonnegative "
                           "static offsets");
      return failure();
    }
    // Both shapes are static, so allocation creates no dimension queries
    // through the temporary conversion. Dynamic layout entries still need
    // explicit symbol operands.
    Value newDst = createFallbackBuffer(rewriter, conversion.getLoc(), dst);
    rewriter.create<hivm::CopyOp>(conversion.getLoc(), TypeRange{}, src,
                                  newDst);
    rewriter.replaceAllUsesWith(dst, newDst);
    rewriter.eraseOp(conversion);
  }
  return success();
}

void mlir::hivm::populatePropagateAlignUpToRootAllocationPattern(
    RewritePatternSet &patterns, std::string alignDimAttrName,
    std::string alignBytesAttrName) {
  patterns.add<PropagateAlignUpToRootAllocationPattern>(
      patterns.getContext(), alignDimAttrName, alignBytesAttrName);
}

std::pair<llvm::SmallVector<int32_t>, llvm::SmallVector<int32_t>>
mlir::hivm::unionAlignInfo(const ArrayRef<int32_t> &alignDims,
                           const ArrayRef<int32_t> &alignBytes,
                           const ArrayRef<int32_t> &otherAlignDims,
                           const ArrayRef<int32_t> &otherAlignBytes,
                           bool isSorted) {
  // sort according to dimensions
  std::vector<std::pair<int32_t, int32_t>> sortedAlignInfos;
  std::vector<std::pair<int32_t, int32_t>> sortedOtherAlignInfos;
  if (isSorted) {
    for (auto [dim, byte] : llvm::zip(alignDims, alignBytes)) {
      sortedAlignInfos.emplace_back(dim, byte);
    }
    for (auto [dim, byte] : llvm::zip(otherAlignDims, otherAlignBytes)) {
      sortedOtherAlignInfos.emplace_back(dim, byte);
    }
  } else {
    sortedAlignInfos = sortAlignInfo(alignDims, alignBytes);
    sortedOtherAlignInfos = sortAlignInfo(otherAlignDims, otherAlignBytes);
  }

  llvm::SmallVector<int32_t> unionAlignDims;
  llvm::SmallVector<int32_t> unionAlignBytes;

  auto thisIt = sortedAlignInfos.begin();
  auto thatIt = sortedOtherAlignInfos.begin();
  while (thisIt != sortedAlignInfos.end() &&
         thatIt != sortedOtherAlignInfos.end()) {
    if (thisIt->first < thatIt->first) {
      unionAlignDims.push_back(thisIt->first);
      unionAlignBytes.push_back(thisIt->second);
      thisIt++;
    } else if (thisIt->first > thatIt->first) {
      unionAlignDims.push_back(thatIt->first);
      unionAlignBytes.push_back(thatIt->second);
      thatIt++;
    } else {
      assert(thisIt->first == thatIt->first);
      unionAlignDims.push_back(thisIt->first);
      unionAlignBytes.push_back(std::lcm(thisIt->second, thatIt->second));
      thisIt++;
      thatIt++;
    }
  }

  auto leftIt = thisIt == sortedAlignInfos.end() ? thatIt : thisIt;
  const auto &leftAlignInfos = thisIt == sortedAlignInfos.end()
                                   ? sortedOtherAlignInfos
                                   : sortedAlignInfos;
  for (auto it = leftIt; it < leftAlignInfos.end(); it++) {
    unionAlignDims.push_back(it->first);
    unionAlignBytes.push_back(it->second);
  }
  return std::make_pair(unionAlignDims, unionAlignBytes);
}

std::optional<annotation::MarkOp> mlir::hivm::createAlignMarkOp(
    OpBuilder &builder, const Location loc, Value markedVal,
    ArrayRef<int32_t> alignDims, ArrayRef<int32_t> alignBytes,
    std::string alignDimAttrName, std::string alignBytesAttrName) {
  if (alignDims.empty())
    return std::nullopt;
  auto point = builder.saveInsertionPoint();
  builder.setInsertionPointAfterValue(markedVal);
  auto markOp = builder.create<annotation::MarkOp>(loc, markedVal);
  markOp->setAttr(alignDimAttrName, builder.getDenseI32ArrayAttr(alignDims));
  markOp->setAttr(alignBytesAttrName, builder.getDenseI32ArrayAttr(alignBytes));
  builder.restoreInsertionPoint(point);
  return markOp;
}

OpFoldResult mlir::hivm::AlignUpOFR(OpBuilder &b, const Location loc,
                                    OpFoldResult lenOFR, uint64_t alignUnit) {
  assert(alignUnit != 0);
  auto lenConst = getConstantIntValue(lenOFR);
  if (lenConst.has_value())
    return b.getIndexAttr(AlignUp(lenConst.value(), alignUnit));
  if (alignUnit == 1)
    return lenOFR;
  Value lenVal = lenOFR.get<Value>();
  Value padVal =
      b.create<arith::ConstantOp>(loc, b.getIndexAttr(alignUnit - 1));
  Value ceilVal = b.create<arith::AddIOp>(loc, lenVal, padVal);
  Value unitVal = b.create<arith::ConstantOp>(loc, b.getIndexAttr(alignUnit));
  Value remVal = b.create<arith::RemSIOp>(loc, ceilVal, unitVal);
  Value alignVal = b.create<arith::SubIOp>(loc, ceilVal, remVal);
  return alignVal;
}

std::pair<SmallVector<OpFoldResult>, SmallVector<OpFoldResult>>
mlir::hivm::calculateAlignedShape(OpBuilder &b, const Location loc,
                                  const SmallVector<OpFoldResult> &shape,
                                  const SmallVector<int> &alignUnits) {
  // expand shape (s0, s1, ... sn) to (s0, s1, ... sn, 1) for processing
  // storage alignment of last dimenstion with stride
  SmallVector<OpFoldResult> subShape(shape);
  subShape.push_back(b.getIndexAttr(1));
  SmallVector<OpFoldResult> alignedShape(subShape.size());
  assert(alignUnits.size() <= alignedShape.size());
  for (size_t dim = 0; dim < alignUnits.size(); ++dim) {
    alignedShape[dim] = AlignUpOFR(b, loc, subShape[dim], alignUnits[dim]);
  }
  return std::make_pair(alignedShape, subShape);
}

/// Replace all uses of %from are replaced with %to. For view-like ops (e.g.,
/// memref.subview), the result type may depend on the operand type, so we
/// cannot just replace all uses.
/// This implementation is based on the (static) function `void
/// replaceAndPropagateMemRefType()` in:
/// mlir/lib/Dialect/MemRef/Transforms/IndependenceTransforms.cpp
///
/// Handled memref ops: cast/subview/collapse_shape/expand_shape/reshape.
/// Note: memref.view cannot be aligned, because it assumes empty layout
/// Dispatch a single (conversion, use) pair through the push-down rules.
///
/// Extracted from `replaceAndPropagateMemRefType` so that
/// `retryDeferredPropagation` can re-run the exact same dispatch on a deferred
/// use instead of duplicating the rule table.
static FailureOrCastVec
pushDownConversionCastThroughUse(RewriterBase &rewriter,
                                 UnrealizedConversionCastOp conversion,
                                 OpOperand *use) {
  Operation *user = use->getOwner();
  // Handle common memref dialect ops that produce new memrefs and must
  // be recreated with the new result type.
  return TypeSwitch<Operation *, FailureOrCastVec>(user)
      .Case([&rewriter, &conversion](memref::SubViewOp subviewOp) {
        auto res = propagateSubViewOp(rewriter, conversion, subviewOp);
        return UnrealizedCastOpVec{res};
      })
      .Case([&rewriter, &conversion](memref::CollapseShapeOp collapseOp) {
        return propagateCollapseShapeOp(rewriter, conversion, collapseOp);
      })
      .Case([&rewriter, &conversion](memref::ExpandShapeOp expandOp) {
        auto res = propagateExpandShapeOp(rewriter, conversion, expandOp);
        return UnrealizedCastOpVec{res};
      })
      .Case([&rewriter, &conversion](memref::ReshapeOp reshapeOp) {
        return propagateReshapeOp(rewriter, conversion, reshapeOp);
      })
      .Case([&rewriter, &conversion](memref::CastOp castOp) {
        return propagateCastOp(rewriter, conversion, castOp);
      })
      .Case([&rewriter, &conversion](hivm::BitcastOp bitcastOp) {
        return propagateBitcastOp(rewriter, conversion, bitcastOp);
      })
      .Case([&rewriter, &conversion, &use](scf::ForOp forOp) {
        unsigned int initIndx = forOp.getTiedLoopResult(use).getResultNumber();
        return propagateScfForOp(rewriter, conversion, forOp, initIndx);
      })
      .Case([&rewriter, &conversion, &use](scf::YieldOp yieldOp) {
        return propagateYieldOp(rewriter, conversion, yieldOp,
                                use->getOperandNumber());
      })
      .Case([&rewriter, &conversion, &use](scope::ReturnOp returnOp) {
        return propagateScopeReturnOp(rewriter, conversion, returnOp,
                                      use->getOperandNumber());
      })
      .Case([&rewriter](arith::SelectOp selectOp) {
        return propagateSelectOp(rewriter, selectOp);
      })
      .Case([&rewriter, &conversion](UnrealizedConversionCastOp conversionOp) {
        return propagateUnrealizedConversionCastOp(rewriter, conversion,
                                                   conversionOp);
      })
      .Case([&](func::CallOp callOp) {
        return propagateFuncCallOp(rewriter, conversion, callOp);
      })
      .Default([&rewriter, &conversion, &user](Operation *op) {
        return propagateDefaultOp(rewriter, conversion, op, user);
      });
}

/// Push the casts in `worklist` as far down the IR as the rules allow, growing
/// the worklist with every cast the rules create. Uses that cannot be pushed
/// are tagged with `propagateFailureName` on both the cast and the user, which
/// is how `handlePropagateFailure` and `retryDeferredPropagation` find them
/// later. Does not erase anything; the caller owns cleanup.
static void driveConversionCastPushDown(RewriterBase &rewriter,
                                        UnrealizedCastOpVec &worklist) {
  for (size_t i = 0; i < worklist.size(); ++i) {
    UnrealizedConversionCastOp conversion = worklist[i];
    // Warning: must store users in a vector because rewriting modifies
    // def-use chain
    SmallVector<OpOperand *> uses = llvm::map_to_vector(
        conversion->getUses(), [](OpOperand &operand) { return &operand; });
    for (OpOperand *use : uses) {
      Operation *user = use->getOwner();
      auto res = pushDownConversionCastThroughUse(rewriter, conversion, use);
      // Defer CopyOp sync until after all allocations are rewritten
      // (EnableStrideAlign calls hivm::handlePropagateFailure).
      if (failed(res)) {
        conversion->setAttr(propagateFailureName, rewriter.getUnitAttr());
        user->setAttr(propagateFailureName, rewriter.getUnitAttr());
        continue;
      }

      for (auto newOp : res.value()) {
        if (newOp != conversion) {
          worklist.push_back(newOp);
        }
      }
    }
  }
}

LogicalResult mlir::hivm::replaceAndPropagateMemRefType(RewriterBase &rewriter,
                                                        const Location loc,
                                                        Value from, Value to) {
  OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointAfterValue(to);

  // Wrap new results in unrealized_conversion_cast and replace all uses of
  // the original op.
  UnrealizedCastOpVec unrealizedConversions;
  auto initConversion =
      rewriter.create<UnrealizedConversionCastOp>(loc, from.getType(), to);
  unrealizedConversions.push_back(initConversion);
  rewriter.replaceAllUsesWith(from, initConversion.getResult(0));

  // Push unrealized_conversion_cast ops further down in the IR. I.e., try to
  // wrap results instead of operands in a cast.
  driveConversionCastPushDown(rewriter, unrealizedConversions);

  // Erase all unrealized_conversion_cast ops without uses.
  for (auto op : unrealizedConversions)
    if (op->getUses().empty())
      rewriter.eraseOp(op);

  return success();
}

unsigned mlir::hivm::retryDeferredPropagation(RewriterBase &rewriter,
                                              func::FuncOp funcOp) {
  // Allocations are widened one at a time, so a type-equality join such as
  // `arith.select` or a two-sided `scf.yield` is first visited while only one
  // of its operands carries a cast. That visit legitimately fails. By the time
  // every allocation has had its turn the remaining casts are all in place, so
  // the same dispatch can succeed - but nothing re-attempts it, and the
  // fallback would hand each failing use a private buffer, splitting one
  // logical storage into several.
  //
  // Re-attempt every deferred use until a round makes no progress. Clearing
  // the markers before re-dispatching lets `driveConversionCastPushDown` set
  // them again for whatever still fails, so the markers stay accurate for
  // `handlePropagateFailure` either way.
  constexpr unsigned kMaxRounds = 8;
  unsigned totalResolved = 0;

  UnrealizedCastOpVec touched;
  for (unsigned round = 0; round < kMaxRounds; ++round) {
    SmallVector<UnrealizedConversionCastOp> deferred;
    funcOp.walk([&deferred](UnrealizedConversionCastOp conversion) {
      if (conversion->hasAttr(propagateFailureName))
        deferred.push_back(conversion);
    });
    if (deferred.empty())
      break;

    // Nothing is erased inside a round, so the cast handles above stay valid.
    // User handles do not: a successful push-down calls `replaceOp` on the
    // user. Progress is therefore measured on the casts, which survive.
    unsigned resolvedThisRound = 0;
    for (UnrealizedConversionCastOp conversion : deferred) {
      conversion->removeAttr(propagateFailureName);
      bool hasPendingUse = false;
      for (OpOperand &use : conversion->getUses()) {
        if (!use.getOwner()->hasAttr(propagateFailureName))
          continue;
        use.getOwner()->removeAttr(propagateFailureName);
        hasPendingUse = true;
      }
      if (!hasPendingUse)
        continue;

      UnrealizedCastOpVec worklist{conversion};
      driveConversionCastPushDown(rewriter, worklist);
      touched.append(worklist.begin(), worklist.end());

      // The marker is back only if some use still refuses the widened type.
      if (!conversion->hasAttr(propagateFailureName))
        ++resolvedThisRound;
    }

    LDBG("retryDeferredPropagation round "
         << round << " resolved " << resolvedThisRound << " deferred cast(s)");
    totalResolved += resolvedThisRound;
    // Progress is measured in resolved casts, not in the number of remaining
    // markers: a successful push-down can create fresh casts whose own users
    // fail, so the marker count may rise while real progress is being made.
    if (resolvedThisRound == 0)
      break;
  }

  // `touched` can list the same cast once per round, so erase at most once.
  DenseSet<Operation *> erased;
  for (UnrealizedConversionCastOp conversion : touched)
    if (erased.insert(conversion).second && conversion->getUses().empty())
      rewriter.eraseOp(conversion);

  return totalResolved;
}

mlir::LogicalResult PropagateAlignUpToRootAllocationPattern::matchAndRewrite(
    annotation::MarkOp markOp, mlir::PatternRewriter &rewriter) const {
  auto alignDims = markOp->getAttrOfType<DenseI32ArrayAttr>(alignDimAttrName_);
  auto alignBytes =
      markOp->getAttrOfType<DenseI32ArrayAttr>(alignBytesAttrName_);
  if (alignDims == nullptr || alignBytes == nullptr)
    return failure();
  if (alignDims.size() != alignBytes.size())
    return markOp.emitError() << "Mismatched storage align marks";
  auto markSrc = markOp.getSrc();
  if (isa<BlockArgument>(markSrc) &&
      !isa<scf::ForOp>(cast<BlockArgument>(markSrc).getOwner()->getParentOp()))
    return markOp.emitError()
           << "Cannot align " << markSrc << " across blocks.";
  if (isa<UnrankedMemRefType>(markSrc.getType()))
    return markOp.emitError() << "Cannot align unranked memref " << markSrc;

  LogicalResult result = success();
  if (markSrc.getDefiningOp()) {
    result = propagateAlignUpFromResult(rewriter, cast<OpResult>(markSrc),
                                        markOp, alignDims, alignBytes,
                                        alignDimAttrName_, alignBytesAttrName_);
  } else if (isa<BlockArgument>(markSrc) &&
             isa<scf::ForOp>(
                 cast<BlockArgument>(markSrc).getOwner()->getParentOp())) {
    auto blockArgument = cast<BlockArgument>(markSrc);
    auto scfForOp = cast<scf::ForOp>(blockArgument.getOwner()->getParentOp());
    result = propagateAlignUp(rewriter, scfForOp, blockArgument, alignDims,
                              alignBytes);
  }

  rewriter.modifyOpInPlace(markOp, [&]() {
    removeMarkOpAttr(markOp, llvm::StringRef(alignDimAttrName_), rewriter,
                     false /*removeOp*/);
    removeMarkOpAttr(markOp, llvm::StringRef(alignBytesAttrName_), rewriter,
                     false /*removeOp*/);
  });
  if (markOp.isAttrEmpty()) {
    rewriter.eraseOp(markOp);
  }
  return result;
}

LogicalResult PropagateAlignDownToLeafOperandsPattern::matchAndRewrite(
    annotation::MarkOp markOp, mlir::PatternRewriter &rewriter) const {
  if (!utils::isAnnotationWithAttr(markOp, StrideAlignDimsAttr::name)) {
    return failure();
  }

  auto alignDims =
      markOp->getAttrOfType<DenseI32ArrayAttr>(hivm::StrideAlignDimsAttr::name);
  auto alignBytes = markOp->getAttrOfType<DenseI32ArrayAttr>(
      hivm::StrideAlignValueInByteAttr::name);
  assert(alignDims != nullptr);
  assert(alignBytes != nullptr);

  return propagateDownAlignInfo(rewriter, markOp.getSrc(), alignDims,
                                alignBytes);
}
