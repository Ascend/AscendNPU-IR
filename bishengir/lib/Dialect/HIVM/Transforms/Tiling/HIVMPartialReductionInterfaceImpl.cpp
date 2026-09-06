//===- HIVMPartialReductionInterfaceImpl.cpp ------------------------------===//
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
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/HIVMTilingInterfaceImpl.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hivm;

namespace {

/// Stage-1 envelope matching AutoVectorizeV2 `shouldUseTileReductionUsingForV2`
/// plus HIVM-native restrictions: rank-preserving last-axis reduction, one
/// destination, and a supported elementwise combiner.
static LogicalResult checkVReducePartialReductionLegality(VReduceOp op) {
  if (!op.hasPureTensorSemantics())
    return op.emitOpError("expected operation to have tensor semantics");
  if (op.isWithIndex() || op.getIndices() || op.getDst().size() != 1)
    return op.emitOpError(
        "partial reduction only supports a single destination");

  SmallVector<int64_t> reductionDims;
  op.getReductionLoopDims(reductionDims);
  if (reductionDims.size() != 1)
    return op.emitOpError(
        "partial reduction requires exactly one reduction dimension");
  if (op.getNumParallelLoops() == 0)
    return op.emitOpError(
        "partial reduction requires at least one parallel dimension");
  if (reductionDims.front() != static_cast<int64_t>(op.getNumLoops() - 1))
    return op.emitOpError(
        "partial reduction requires the reduction dimension to be last");

  switch (op.getArithAttr().getReduceOp()) {
  case ReduceOperation::sum:
  case ReduceOperation::prod:
  case ReduceOperation::max:
  case ReduceOperation::min:
    break;
  default:
    return op.emitOpError("unsupported reduction kind for partial reduction");
  }
  if (!op.getInit())
    return op.emitOpError(
        "failed to get an identity value for the reduction operation");
  return success();
}

static FailureOr<Operation *> createPartialCombineOp(OpBuilder &b, Location loc,
                                                     VReduceOp reduceOp,
                                                     Value lhs, Value rhs,
                                                     Value dest) {
  SmallVector<Type> resultTypes{dest.getType()};
  SmallVector<Value> inputs{lhs, rhs};
  SmallVector<Value> outputs{dest};
  switch (reduceOp.getArithAttr().getReduceOp()) {
  case ReduceOperation::sum:
    return b.create<VAddOp>(loc, resultTypes, inputs, outputs).getOperation();
  case ReduceOperation::prod:
    return b.create<VMulOp>(loc, resultTypes, inputs, outputs).getOperation();
  case ReduceOperation::max:
    return b
        .create<VMaxOp>(loc, resultTypes, inputs, outputs,
                        /*isSigned=*/!reduceOp.getUnsignedSrc())
        .getOperation();
  case ReduceOperation::min:
    return b
        .create<VMinOp>(loc, resultTypes, inputs, outputs,
                        /*isSigned=*/!reduceOp.getUnsignedSrc())
        .getOperation();
  default:
    return reduceOp.emitOpError(
        "unsupported reduction kind for partial reduction");
  }
}

struct VReduceOpPartialReductionInterface
    : public PartialReductionOpInterface::ExternalModel<
          VReduceOpPartialReductionInterface, VReduceOp> {
  FailureOr<SmallVector<Value>> generateInitialTensorForPartialReduction(
      Operation *op, OpBuilder &b, Location loc, ArrayRef<OpFoldResult> sizes,
      ArrayRef<int> reductionDims) const {
    auto reduceOp = cast<VReduceOp>(op);
    OpBuilder::InsertionGuard guard(b);
    if (failed(checkVReducePartialReductionLegality(reduceOp)))
      return failure();
    if (sizes.size() != reduceOp.getNumLoops())
      return op->emitOpError("expected one tile size per loop");
    if (reductionDims.size() != 1 ||
        reductionDims.front() != static_cast<int>(reduceOp.getNumLoops() - 1))
      return op->emitOpError("received inconsistent reduction dimensions");

    auto destType = cast<RankedTensorType>(reduceOp.getDstValue().getType());
    auto srcType = cast<RankedTensorType>(reduceOp.getSrc().getType());
    DenseSet<int> reductionDimsSet(reductionDims.begin(), reductionDims.end());

    SmallVector<int64_t> newShape;
    SmallVector<Value> dynamicDims;
    for (int64_t idx : llvm::seq<int64_t>(0, destType.getRank())) {
      if (reductionDimsSet.contains(idx)) {
        OpFoldResult tileSize = sizes[idx];
        if (isConstantIntValue(tileSize, 0)) {
          int64_t dim = srcType.getDimSize(idx);
          newShape.push_back(dim);
          if (ShapedType::isDynamic(dim))
            dynamicDims.push_back(
                b.create<tensor::DimOp>(loc, reduceOp.getSrc(), idx));
        } else {
          dispatchIndexOpFoldResults(tileSize, dynamicDims, newShape);
        }
        continue;
      }
      int64_t dim = destType.getDimSize(idx);
      newShape.push_back(dim);
      if (ShapedType::isDynamic(dim))
        dynamicDims.push_back(
            b.create<tensor::DimOp>(loc, reduceOp.getDstValue(), idx));
    }

    Value emptyTensor = b.create<tensor::EmptyOp>(
        loc, newShape, destType.getElementType(), dynamicDims);
    Attribute initAttr = reduceOp.getInit();
    auto identityAttr = dyn_cast_or_null<TypedAttr>(initAttr);
    if (!identityAttr)
      return op->emitOpError(
          "failed to get an identity value for the reduction operation");
    Value identity = b.create<arith::ConstantOp>(loc, identityAttr);
    auto fillOp = b.create<linalg::FillOp>(loc, identity, emptyTensor);
    return SmallVector<Value>{fillOp.getResult(0)};
  }

  FailureOr<TilingResult>
  tileToPartialReduction(Operation *op, OpBuilder &b, Location loc,
                         ValueRange init, ArrayRef<OpFoldResult> offsets,
                         ArrayRef<OpFoldResult> sizes,
                         ArrayRef<int> reductionDims) const {
    auto reduceOp = cast<VReduceOp>(op);
    OpBuilder::InsertionGuard guard(b);
    if (failed(checkVReducePartialReductionLegality(reduceOp)))
      return failure();
    if (init.size() != 1)
      return op->emitOpError("expected a single partial reduction init");
    if (offsets.size() != reduceOp.getNumLoops() ||
        sizes.size() != reduceOp.getNumLoops())
      return op->emitOpError("expected one offset and tile size per loop");
    if (reductionDims.size() != 1 ||
        reductionDims.front() != static_cast<int>(reduceOp.getNumLoops() - 1))
      return op->emitOpError("received inconsistent reduction dimensions");

    int64_t rank =
        cast<RankedTensorType>(reduceOp.getSrc().getType()).getRank();
    SmallVector<OpFoldResult> strides(rank, b.getIndexAttr(1));
    Value tiledSrc = b.create<tensor::ExtractSliceOp>(loc, reduceOp.getSrc(),
                                                      offsets, sizes, strides);

    SmallVector<OpFoldResult> initOffsets(rank, b.getIndexAttr(0));
    Value tiledInit = b.create<tensor::ExtractSliceOp>(
        loc, init.front(), initOffsets, sizes, strides);

    FailureOr<Operation *> combineOp = createPartialCombineOp(
        b, loc, reduceOp, tiledSrc, tiledInit, tiledInit);
    if (failed(combineOp))
      return failure();
    return TilingResult{{*combineOp},
                        SmallVector<Value>((*combineOp)->getResults())};
  }

  FailureOr<MergeResult> mergeReductions(Operation *op, OpBuilder &b,
                                         Location loc, ValueRange partialReduce,
                                         ArrayRef<int> reductionDims) const {
    auto reduceOp = cast<VReduceOp>(op);
    if (failed(checkVReducePartialReductionLegality(reduceOp)))
      return failure();
    if (partialReduce.size() != 1)
      return op->emitOpError("expected a single partial reduction value");
    if (reductionDims.size() != 1 ||
        reductionDims.front() != static_cast<int>(reduceOp.getNumLoops() - 1))
      return op->emitOpError("received inconsistent reduction dimensions");

    auto mergeOp = b.create<VReduceOp>(
        loc, reduceOp.getResultTypes(), partialReduce.front(),
        reduceOp.getDst(), reduceOp.getArithAttr(),
        reduceOp.getUnsignedSrcAttr(), reduceOp.getTieBreakLeftAttr(),
        reduceOp.getReduceDimsAttr());
    return MergeResult{{mergeOp.getOperation()},
                       SmallVector<Value>(mergeOp->getResults())};
  }
};

} // namespace

void hivm::registerVReducePartialReductionInterface(MLIRContext *ctx) {
  VReduceOp::attachInterface<VReduceOpPartialReductionInterface>(*ctx);
}
