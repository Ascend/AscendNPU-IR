//===- HIVMDMAOps.cpp - HIVM DMA ops implementation -----------------------===//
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
#include "bishengir/Dialect/HIVM/IR/Contracts/DMA/Fixpipe/FixpipePreQuantContract.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.h"
#include "bishengir/Dialect/HIVM/Utils/NddmaBroadcastUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRef/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/VersionTuple.h"

#include <type_traits>

#include "bishengir/Config/bishengir-config.h"
#include "mlir/IR/ValueRange.h"

#define GET_OP_CLASSES
#include "bishengir/Dialect/HIVM/IR/HIVMDMAOps.cpp.inc"

using namespace mlir;
using namespace mlir::hivm;

#define ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(OP_NAME)                \
  Value OP_NAME::getSource() { return getSrc(); }                              \
  Value OP_NAME::getTarget() { return getDst(); }

ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(CopyOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(LoadOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(StoreOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(FixpipeOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(ND2NZOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(NZ2NDOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(L12UBOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(LoadMXScaleOp)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(NCHW2NC1HWC0Op)
ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION(NCHW2C1HWNC0Op)
#undef ENABLE_DEFAULT_COPYOP_INTERFACE_IMPLEMENTATION

// l2_cache_mode is discardable, so ODS does not validate it. Check the i32
// storage before calling the generated load or store enum symbolizer.
template <typename OpTy> static LogicalResult verifyL2CacheMode(OpTy op) {
  auto attr = op->getDiscardableAttr(OpTy::kL2CacheModeAttrName);
  if (!attr)
    return success();
  auto raw = dyn_cast<IntegerAttr>(attr);
  if (!raw || !raw.getType().isSignlessInteger(32))
    return op.emitOpError("attribute 'l2_cache_mode' failed to satisfy "
                          "constraint: 32-bit signless integer attribute");

  constexpr bool isLoad = std::is_same_v<OpTy, LoadOp>;
  if (!op.getL2CacheMode())
    return op.emitOpError(isLoad
                              ? "l2_cache_mode must be 0, 1, 2, 4, 5 or 6"
                              : "UB-to-GM cache mode must be 0, 1, 2, 4 or 12");

  auto src = op.getSrcOperandType();
  auto dst = op.getDstOperandType();
  auto gm = dyn_cast<MemRefType>(isLoad ? src : dst);
  auto ub = isLoad ? dst : src;
  if (!op.hasPureBufferSemantics() || !gm ||
      getOptionalHIVMAddressSpace(ub) != AddressSpace::UB ||
      (gm.getMemorySpace() &&
       getOptionalHIVMAddressSpace(gm) != AddressSpace::GM))
    return op.emitOpError(
        isLoad ? "l2_cache_mode requires a GM-to-UB buffer load"
               : "l2_cache_mode requires a UB-to-GM buffer store");
  return success();
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

static LogicalResult checkLoadOpMemSpace(LoadOp &op) {
  auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
  auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
  auto srcMemSpaceAttr = srcMemRefType.getMemorySpace();
  auto dstMemSpaceAttr = dstMemRefType.getMemorySpace();
  if (srcMemSpaceAttr && dstMemSpaceAttr) {
    auto srcAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(srcMemSpaceAttr);
    auto dstAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr);
    if (!srcAddrSpaceAttr) {
      return op.emitOpError("cast src memory space attr failed!");
    }
    if (!dstAddrSpaceAttr) {
      return op.emitOpError("cast dst memory space attr failed!");
    }

    auto srcAddrSpace = srcAddrSpaceAttr.getAddressSpace();
    auto dstAddrSpace = dstAddrSpaceAttr.getAddressSpace();

    bool isSrcGm = srcAddrSpace == AddressSpace::GM;
    bool isDstGm = dstAddrSpace == AddressSpace::GM;

    // InsertLoadStoreForMixCV inserted tight-coupled loads (e.g. reload of a
    // fixpipe NZ2ND result inside UB) intentionally have src in UB; keep the
    // strict src == gm requirement for ordinary loads.
    bool isInsertedLoad = op->hasAttr(kInsertedLoadAttr::name);
    if ((!isSrcGm && !isInsertedLoad) || isDstGm) {
      return op.emitOpError("only support src == gm and dst != gm currently!");
    }
  }

  return success();
}

static LogicalResult checkLoadOpTensor(LoadOp &op) {
  ShapedType dstOperType = op.getDstOperandType();
  auto resTensorType = cast<RankedTensorType>(op.getResultTensor().getType());
  if (dstOperType.getElementType() != resTensorType.getElementType()) {
    return op.emitOpError(
        "element types of dst src and res should be the same!");
  }

  if (!resTensorType.hasRank()) {
    return op.emitOpError("res should have a known number of dimensions!");
  }

  if (resTensorType.getRank() != dstOperType.getRank()) {
    return op.emitOpError("res and dst should have the same dimensions!");
  }

  auto resShape = resTensorType.getShape();
  if (!op.getPadMode() &&
      failed(verifyCompatibleShape(resShape, dstOperType.getShape()))) {
    return op.emitOpError(
        "if pad_mode is not set, res and dst shape should be the same!");
  }

  return success();
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst) {
  build(odsBuilder, odsState, res, src, dst, /*pad_mode=*/nullptr,
        /*pad_value=*/nullptr, /*left_padding_num=*/nullptr,
        /*right_padding_num=*/nullptr,
        /*init_out_buffer=*/false, /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst,
                   Value left_padding_num) {
  build(odsBuilder, odsState, res, src, dst, /*pad_mode=*/nullptr,
        /*pad_value=*/nullptr, left_padding_num,
        /*right_padding_num=*/nullptr, /*init_out_buffer=*/false,
        /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        /*left_padding_num=*/nullptr,
        /*right_padding_num=*/nullptr, /*init_out_buffer=*/false,
        /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num, /*right_padding_num=*/nullptr,
        /*init_out_buffer=*/false, /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num,
                   bool init_out_buffer) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num, /*right_padding_num=*/nullptr, init_out_buffer,
        /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num,
                   Value right_padding_num) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num, right_padding_num, /*init_out_buffer=*/false,
        /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num,
                   bool init_out_buffer, Value init_condition) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num, /*right_padding_num=*/nullptr, init_out_buffer,
        init_condition, /*may_implicit_transpose_with_last_axis=*/false,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, EvictionPolicyAttr eviction_policy) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        /*left_padding_num=*/nullptr,
        /*right_padding_num=*/nullptr,
        /*init_out_buffer=*/false, /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false, eviction_policy,
        /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num,
                   EvictionPolicyAttr eviction_policy) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num,
        /*right_padding_num=*/nullptr,
        /*init_out_buffer=*/false, /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/false, eviction_policy,
        /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

void LoadOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst, PadModeAttr pad_mode,
                   Value pad_value, Value left_padding_num,
                   bool init_out_buffer,
                   bool may_implicit_transpose_with_last_axis) {
  build(odsBuilder, odsState, res, src, dst, pad_mode, pad_value,
        left_padding_num, /*right_padding_num=*/nullptr, init_out_buffer,
        /*init_condition=*/nullptr,
        /*may_implicit_transpose_with_last_axis=*/
        may_implicit_transpose_with_last_axis,
        /*eviction_policy=*/nullptr, /*broadcast_axes=*/nullptr,
        /*tcoretype=*/nullptr, /*pre_alloc=*/nullptr);
}

/// Pad modes and pad values are paired by contract: PadValue needs a value,
/// PadFirstElem takes none, and an unpadded load carries none either.
static LogicalResult verifyPadValueContract(LoadOp op, PadMode mode) {
  auto padValue = op.getPadValue();
  if (mode == PadMode::PadValue && !padValue)
    return op.emitOpError("if padmode is PadValue, pad_value is required!");
  if (mode == PadMode::PadFirstElem && padValue)
    return op.emitOpError(
        "if padmode is PadFirstElem, pad_value should not be set!");
  if (mode == PadMode::PadNull && padValue)
    return op.emitOpError("pad_mode unset or PadNull: pad_value must not be set!");
  return success();
}

static LogicalResult verifyPadMode(LoadOp op) {
  ShapedType srcOperType = op.getSrcOperandType();
  ShapedType dstOperType = op.getDstOperandType();
  auto srcShape = srcOperType.getShape();
  auto dstShape = dstOperType.getShape();
  // Rank-0 has no last dimension to pad, so the shape checks below cannot run
  // (they use back() and drop_back()), but the pad mode and pad value stay
  // paired on every target.
  if (srcShape.empty() || dstShape.empty()) {
    auto padModeAttr = op.getPadMode();
    return verifyPadValueContract(
        op, padModeAttr ? padModeAttr->getPadmode() : PadMode::PadNull);
  }

  auto padModeAttr = op.getPadMode();
  if (!padModeAttr || padModeAttr->getPadmode() == PadMode::PadNull) {
    // if not set padmode, means dst/src shape is the same, except along the
    // axes declared as broadcast, which verifyBroadcastAxes owns.
    if (!op.getBroadcastAxesAttr() &&
        failed(verifyCompatibleShape(srcShape, dstShape))) {
      return op.emitOpError(
          "pad_mode unset or PadNull: src and dst shapes must match!");
    }

    if (op.getPadValue()) {
      return op.emitOpError(
          "pad_mode unset or PadNull: pad_value must not be set!");
    }

    // PadNull and an absent pad_mode mean the same thing, so neither reaches
    // the padded-shape checks below.
    return success();
  }

  auto padval = op.getPadValue();
  if (padModeAttr) {
    // check pad value
    PadMode pm = padModeAttr->getPadmode();
    if (pm == PadMode::PadValue && !padval) {
      return op.emitOpError("if padmode is PadValue, pad_value is required!");
    }

    if (pm == PadMode::PadFirstElem && padval) {
      return op.emitOpError(
          "if padmode is PadFirstElem, pad_value should not be set!");
    }

    if (failed(
            verifyCompatibleShape(srcShape.drop_back(), dstShape.drop_back())))
      return op.emitOpError() << "only the last dimension can be different";

    if (!ShapedType::isDynamic(srcShape.back()) &&
        !ShapedType::isDynamic(dstShape.back()) &&
        dstShape.back() < srcShape.back())
      return op.emitOpError() << "dst last dimension cannot be less than src's";
  }

  // check padval dtype
  if (padval && padval.getType() != dstOperType.getElementType()) {
    return op.emitOpError(
        "dtype of pad_value and element type of dst/src should be the same!");
  }

  return success();
}

/// Verify the no-pad A6 broadcast contract. Descriptor field limits and 128B
/// row selection belong to the templates, with an equivalent scalar fallback.
static LogicalResult verifyBroadcastAxes(LoadOp &op) {
  DenseI64ArrayAttr broadcastAxes = op.getBroadcastAxesAttr();
  if (!broadcastAxes)
    return success();

  // The in-row padded form returns from verify() before this function runs,
  // so reaching here means the legacy templates will be used. They carry
  // neither an axis mask nor a right count, so the combination cannot lower.
  auto padMode = op.getPadMode();
  const bool padded =
      (padMode && padMode->getPadmode() != PadMode::PadNull) ||
      op.getPadValue() || op.getLeftPaddingNum() || op.getRightPaddingNum();
  if (padded)
    return op.emitOpError(
        "broadcast_axes cannot be combined with padding in the legacy load "
        "form");

  if (op.getInitOutBuffer() || op.getInitCondition())
    return op.emitOpError(
        "broadcast_axes cannot be combined with initialization yet");

  if (op.getMayImplicitTransposeWithLastAxis())
    return op.emitOpError(
        "broadcast_axes does not support the implicit transpose with the "
        "last axis");

  ShapedType srcOperType = op.getSrcOperandType();
  ShapedType dstOperType = op.getDstOperandType();
  ArrayRef<int64_t> srcShape = srcOperType.getShape();
  ArrayRef<int64_t> dstShape = dstOperType.getShape();

  const int64_t rank = srcOperType.getRank();
  if (rank != 2 && rank != 3)
    return op.emitOpError("broadcast_axes only supports rank 2 or 3 loads");

  if (!isa<MemRefType>(srcOperType) || !isa<MemRefType>(dstOperType))
    return op.emitOpError("broadcast_axes only supports a GM -> UB transfer");

  ArrayRef<int64_t> axes = broadcastAxes.asArrayRef();
  if (axes.empty())
    return op.emitOpError("broadcast_axes expects at least one axis");

  // The legacy memref ABI has no allocation length. Admit dynamic extents
  // only when existing view SSA proves they stay inside a static backing
  // allocation; the template separately guards descriptor/address arithmetic.
  if ((!srcOperType.hasStaticShape() &&
       !nddma::isBoundedBroadcastView(op.getSrc(), false)) ||
      (!dstOperType.hasStaticShape() &&
       !nddma::isBoundedBroadcastView(op.getDst(), true)))
    return op.emitOpError("dynamic broadcast requires a bounded static-backed "
                          "view; allocation length is unavailable in the legacy ABI");

  SmallVector<bool> isBroadcast(rank, false);
  for (int64_t axis : axes) {
    if (axis < 0 || axis >= rank)
      return op.emitOpError("broadcast axis ")
             << axis << " is out of range for rank " << rank;
    if (isBroadcast[axis])
      return op.emitOpError("broadcast axes must be unique");
    isBroadcast[axis] = true;
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (isBroadcast[dim]) {
      if (srcShape[dim] != 1 ||
          (!ShapedType::isDynamic(dstShape[dim]) && dstShape[dim] <= 1))
        return op.emitOpError("broadcast axis ")
               << dim << " needs src extent 1 and dst extent > 1, got src "
               << srcShape[dim] << " and dst " << dstShape[dim];
      continue;
    }
    // A dynamic extent is compared by the template at run time, which traps
    // when the two sides disagree; the verifier does not try to prove it.
    if (ShapedType::isDynamic(srcShape[dim]) ||
        ShapedType::isDynamic(dstShape[dim]))
      continue;
    if (srcShape[dim] != dstShape[dim])
      return op.emitOpError("non-broadcast axis ")
             << dim << " must have the same extent on src and dst, got src "
             << srcShape[dim] << " and dst " << dstShape[dim];
  }

  Type elementType = srcOperType.getElementType();
  if (!(elementType.isInteger(8) || elementType.isInteger(16) ||
        elementType.isInteger(32) || elementType.isF16() ||
        elementType.isBF16() || elementType.isF32() ||
        isa<Float8E4M3FNType, Float8E5M2Type>(elementType)))
    return op.emitOpError("broadcast_axes has an unsupported element type");

  // broadcast_axes only applies to a resolved GM -> UB transfer. Never assert
  // on an unresolved bufferization space, or reinterpret an unknown tensor as GM.
  auto srcMemref = dyn_cast<MemRefType>(srcOperType);
  auto dstMemref = dyn_cast<MemRefType>(dstOperType);
  auto srcSpace =
      srcMemref ? dyn_cast_or_null<AddressSpaceAttr>(srcMemref.getMemorySpace())
                : AddressSpaceAttr{};
  auto dstSpace =
      dstMemref ? dyn_cast_or_null<AddressSpaceAttr>(dstMemref.getMemorySpace())
                : AddressSpaceAttr{};
  if (!srcSpace || !dstSpace ||
      srcSpace.getAddressSpace() != AddressSpace::GM ||
      dstSpace.getAddressSpace() != AddressSpace::UB)
    return op.emitOpError("broadcast_axes only supports a GM -> UB transfer");
  ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
  if (!moduleOp || !hacc::utils::hasTargetAttr(moduleOp) ||
      !hacc::utils::isAscend960(moduleOp))
    return op.emitOpError(
        "broadcast_axes is only supported on A6 (Ascend960/dav-920r1)");

  return success();
}

// Span is deliberately dispatched before the legacy pad/broadcast verifiers.
// Never reinterpret it as an alignment pad when an optimization is unavailable.
static LogicalResult verifySpanLoad(LoadOp op) {
  auto src = dyn_cast<MemRefType>(op.getSrc().getType());
  auto dst = dyn_cast<MemRefType>(op.getDst().getType());
  auto module = op->getParentOfType<ModuleOp>();
  if (!module || !hacc::utils::hasTargetAttr(module) ||
      !hacc::utils::isAscend960(module))
    return op.emitOpError("span padding requires A6 (Ascend960/dav-920r1)");
  if (!src || !dst || (src.getRank() != 2 && src.getRank() != 3))
    return op.emitOpError("span padding requires rank 2 or 3 memrefs");
  auto ss = dyn_cast_or_null<AddressSpaceAttr>(src.getMemorySpace());
  auto ds = dyn_cast_or_null<AddressSpaceAttr>(dst.getMemorySpace());
  if (!ss || !ds || ss.getAddressSpace() != AddressSpace::GM ||
      ds.getAddressSpace() != AddressSpace::UB)
    return op.emitOpError("span padding requires GM -> UB");
  Type elem = src.getElementType();
  if (!(elem.isInteger(8) || elem.isInteger(16) || elem.isInteger(32) ||
        elem.isF16() || elem.isBF16() || elem.isF32() ||
        isa<Float8E4M3FNType, Float8E5M2Type>(elem)))
    return op.emitOpError("span padding has an unsupported element type");
  if (!op.getPadMode() ||
      op.getPadModeAttr().getPadmode() != PadMode::PadValue ||
      !op.getPadValue() || op.getPadValue().getType() != elem)
    return op.emitOpError(
        "span padding requires PadValue and a matching value");
  // A left count that is absent is the same as zero, so only the right count
  // has to be present; both are index-typed when they appear.
  if (!op.getRightPaddingNum() ||
      !op.getRightPaddingNum().getType().isIndex() ||
      (op.getLeftPaddingNum() && !op.getLeftPaddingNum().getType().isIndex()))
    return op.emitOpError(
        "span padding requires an index right count and an optional index "
        "left count");
  if (op.getInitOutBuffer() || op.getInitCondition() ||
      op.getMayImplicitTransposeWithLastAxis())
    return op.emitOpError(
        "span padding does not support initialization or transpose");
  const int64_t rank = src.getRank();
  SmallVector<bool> axes(rank, false);
  if (auto attr = op.getBroadcastAxesAttr()) {
    if (attr.asArrayRef().empty())
      return op.emitOpError("broadcast_axes expects at least one axis");
    for (int64_t axis : attr.asArrayRef()) {
      if (axis < 0 || axis >= rank - 1 || axes[axis])
        return op.emitOpError(
            "span broadcast axes must be unique non-last axes");
      axes[axis] = true;
    }
  }
  for (int64_t i = 0; i < rank - 1; ++i) {
    int64_t s = src.getDimSize(i), d = dst.getDimSize(i);
    if (axes[i]) {
      if ((!ShapedType::isDynamic(s) && s != 1) ||
          (!ShapedType::isDynamic(d) && d < 1))
        return op.emitOpError(
            "span broadcast requires unit source and positive destination");
    } else if (!ShapedType::isDynamic(s) && !ShapedType::isDynamic(d) &&
               s != d) {
      return op.emitOpError("span non-broadcast dimensions must match");
    }
  }
  auto lp = getConstantIntValue(op.getLeftPaddingNum());
  if (!op.getLeftPaddingNum())
    lp = 0;  // an absent left count reads as zero
  auto rp = getConstantIntValue(op.getRightPaddingNum());
  if ((lp && *lp < 0) || (rp && *rp < 0))
    return op.emitOpError("span padding counts must be nonnegative");
  int64_t w = src.getDimSize(rank - 1), d = dst.getDimSize(rank - 1);
  if (lp && rp && !ShapedType::isDynamic(w) && !ShapedType::isDynamic(d) &&
      (*lp > d || w > d - *lp || *rp != d - *lp - w))
    return op.emitOpError("span requires D = lp + W + rp without overflow");
  for (Value value : {op.getSrc(), op.getDst()}) {
    auto type = cast<MemRefType>(value.getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(utils::getStridesAndOffsetCompat(type, strides, offset)) ||
        (!ShapedType::isDynamic(strides.back()) && strides.back() != 1) ||
        (!ShapedType::isDynamic(offset) && offset < 0))
      return op.emitOpError(
          "span requires contiguous rows and nonnegative offsets");
    // Accumulate the exact touched extent, not size*stride (which includes
    // holes). Unknown components stay unknown, never substituted with one.
    std::optional<int64_t> span = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
      int64_t n = type.getDimSize(i), st = strides[i];
      if ((!ShapedType::isDynamic(st) && st < 0) ||
          (span && !ShapedType::isDynamic(st) && !ShapedType::isDynamic(n) &&
           i < rank - 1 && st < *span))
        return op.emitOpError("span rows or planes overlap");
      if (!span || ShapedType::isDynamic(n) || ShapedType::isDynamic(st)) {
        span.reset();
      } else if (n == 0) {
        span = 0;
      } else if (n > 1) {
        if (st > (INT64_MAX - *span) / (n - 1))
          return op.emitOpError("span address range overflows");
        *span += (n - 1) * st;
      }
    }
    if (span && !ShapedType::isDynamic(offset) &&
        offset > INT64_MAX / (elem.getIntOrFloatBitWidth() / 8) - *span)
      return op.emitOpError("span address range overflows");
    // Check statically known backing allocations. Dynamic views retain the
    // original load/copy validity contract, not a new caller capacity ABI.
    Value root = value;
    while (true) {
      if (auto v = root.getDefiningOp<memref::SubViewOp>())
        root = v.getSource();
      else if (auto v = root.getDefiningOp<memref::CastOp>())
        root = v.getSource();
      else if (auto v = root.getDefiningOp<memref::ReinterpretCastOp>())
        root = v.getSource();
      else if (auto v = root.getDefiningOp<memref::ExpandShapeOp>())
        root = v.getSrc();
      else if (auto v = root.getDefiningOp<memref::CollapseShapeOp>())
        root = v.getSrc();
      else
        break;
    }
    auto rootType = cast<MemRefType>(root.getType());
    SmallVector<int64_t> rootStrides;
    int64_t rootOffset;
    if (span && *span > 0 && !ShapedType::isDynamic(offset) &&
        rootType.hasStaticShape() &&
        succeeded(utils::getStridesAndOffsetCompat(rootType, rootStrides,
                                                   rootOffset)) &&
        !ShapedType::isDynamic(rootOffset) && rootOffset >= 0) {
      std::optional<int64_t> bound = rootOffset;
      bool empty = false;
      for (auto [n, st] : llvm::zip(rootType.getShape(), rootStrides)) {
        empty |= n == 0;
        if (ShapedType::isDynamic(st) || st < 0 ||
            (n > 1 && st > (INT64_MAX - *bound) / (n - 1))) {
          bound.reset();
          break;
        }
        if (n > 1)
          *bound += (n - 1) * st;
      }
      if (bound && *bound < INT64_MAX) {
        *bound = empty ? rootOffset : *bound + 1;
        if (offset > *bound || *span > *bound - offset)
          return op.emitOpError("span view exceeds its backing allocation");
      }
    }
  }
  return success();
}

bool LoadOp::isSpanPaddedLoad() {
  // Only A6 has the span templates; the A5 path keeps the legacy padding.
  auto module = getOperation()->template getParentOfType<ModuleOp>();
  if (!module || !hacc::utils::isAscend960(module))
    return false;

  auto isNonDefault = [](Value value) {
    if (!value)
      return false;
    if (auto constant = getConstantIntValue(value))
      return *constant != 0;
    // A dynamic count may be zero at run time, but only the span contract
    // carries a variable padding count, so treat it as span.
    return true;
  };
  // An explicit zero right count is the same as no right count: the in-row
  // form is selected by a right padding that is actually present, so a
  // canonicalization that drops the zero operand cannot change the form.
  return isNonDefault(getRightPaddingNum());
}

LogicalResult LoadOp::verify() {
  if (failed(verifyL2CacheMode(*this)))
    return failure();

  // check element type of src and dst
  ShapedType srcOperType = getSrcOperandType();
  ShapedType dstOperType = getDstOperandType();
  Type srcType = srcOperType.getElementType();

  auto moduleOp =
      this->getOperation()->template getParentOfType<mlir::ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !(hacc::utils::isAscend910_95(moduleOp) ||
        hacc::utils::isRegBasedArch(moduleOp)) &&
      (llvm::isa<mlir::Float8E4M3FNType>(srcType) ||
       llvm::isa<mlir::Float8E5M2Type>(srcType)))
    return emitOpError("Current hardware doesn't support fp8 type");

  if (srcOperType.getElementType() != dstOperType.getElementType()) {
    return emitOpError("element types of dst and src should be the same!");
  }

  // check rank of src dst
  if (!srcOperType.hasRank() || !dstOperType.hasRank()) {
    return emitOpError("src and dst should have a known number of dimensions!");
  }

  if (srcOperType.getRank() != dstOperType.getRank()) {
    return emitOpError("src and dst should have the same dimensions!");
  }


  // The in-row form owns its whole contract: the legacy padding and
  // broadcast rules below describe the destination-anchored form and must
  // not be applied to it.
  if (isSpanPaddedLoad())
    return verifySpanLoad(*this);

  if (failed(verifyPadMode(*this)))
    return failure();

  if (failed(verifyBroadcastAxes(*this)))
    return failure();


  // check mem space in case of memref
  if (hasPureBufferSemantics()) {
    return checkLoadOpMemSpace(*this);
  }

  // in case of tensor
  if (hasPureTensorSemantics()) {
    return checkLoadOpTensor(*this);
  }

  return emitOpError("dst/src should be memref/memref or tensor/tensor, res "
                     "should be tensor!");
}

//===----------------------------------------------------------------------===//
// StoreOp
//===----------------------------------------------------------------------===//

static LogicalResult checkStoreOpMemSpace(StoreOp &op) {
  auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
  auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
  auto srcMemSpaceAttr = srcMemRefType.getMemorySpace();
  auto dstMemSpaceAttr = dstMemRefType.getMemorySpace();
  if (srcMemSpaceAttr && dstMemSpaceAttr) {
    auto srcAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(srcMemSpaceAttr);
    auto dstAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr);
    if (!srcAddrSpaceAttr) {
      return op.emitOpError("cast src memory space attr failed!");
    }
    if (!dstAddrSpaceAttr) {
      return op.emitOpError("cast dst memory space attr failed!");
    }

    auto srcAddrSpace = srcAddrSpaceAttr.getAddressSpace();
    auto dstAddrSpace = dstAddrSpaceAttr.getAddressSpace();

    bool isUbtoGm =
        srcAddrSpace == AddressSpace::UB && dstAddrSpace == AddressSpace::GM;

    if (!isUbtoGm) {
      return op.emitOpError("only support store ub to gm currently!");
    }
  }

  return success();
}

static LogicalResult checkStoreOpTensor(StoreOp &op) {
  ShapedType dstOperType = op.getDstOperandType();
  auto resTensorType = cast<RankedTensorType>(op.getResultTensor().getType());
  if (dstOperType.getElementType() != resTensorType.getElementType()) {
    return op.emitOpError(
        "element types of dst src and res should be the same!");
  }

  if (!resTensorType.hasRank()) {
    return op.emitOpError("res should have a known number of dimensions!");
  }

  if (resTensorType.getRank() != dstOperType.getRank()) {
    return op.emitOpError("res and dst should have the same dimensions!");
  }

  return success();
}

void StoreOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange res, Value src, Value dst) {
  build(odsBuilder, odsState, res, src, dst, /*atomic_kind=*/nullptr);
}

LogicalResult StoreOp::verify() {
  if (failed(verifyL2CacheMode(*this)))
    return failure();

  // check element type of src and dst
  ShapedType srcOperType = getSrcOperandType();
  ShapedType dstOperType = getDstOperandType();
  Type srcType = srcOperType.getElementType();

  auto moduleOp =
      this->getOperation()->template getParentOfType<mlir::ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !(hacc::utils::isAscend910_95(moduleOp) ||
        hacc::utils::isRegBasedArch(moduleOp)) &&
      (llvm::isa<mlir::Float8E4M3FNType>(srcType) ||
       llvm::isa<mlir::Float8E5M2Type>(srcType)))
    return emitOpError("Current hardware doesn't support fp8 type");
  if (srcOperType.getElementType() != dstOperType.getElementType()) {
    return emitOpError("element types of dst and src should be the same!");
  }

  // check rank of src dst
  if (!srcOperType.hasRank() || !dstOperType.hasRank()) {
    return emitOpError("src and dst should have a known number of dimensions!");
  }

  if (srcOperType.getRank() != dstOperType.getRank() ||
      failed(verifyCompatibleShape(srcOperType.getShape(),
                                   dstOperType.getShape()))) {
    return emitOpError("src and dst should have the same dimensions!");
  }

  // check mem space in case of memref
  if (hasPureBufferSemantics()) {
    return checkStoreOpMemSpace(*this);
  }

  // in case of tensor
  if (hasPureTensorSemantics()) {
    return checkStoreOpTensor(*this);
  }

  return success();
}

//===----------------------------------------------------------------------===//
// CopyOp
//===----------------------------------------------------------------------===//

static LogicalResult checkCopyOpMemSpace(CopyOp &op) {
  auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
  auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
  auto srcMemSpaceAttr = srcMemRefType.getMemorySpace();
  auto dstMemSpaceAttr = dstMemRefType.getMemorySpace();
  // As infer memscope is supported, memscope is not required.
  // But if memscope exists, only support gm/ub.
  if (srcMemSpaceAttr && dstMemSpaceAttr) {
    auto srcAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(srcMemSpaceAttr);
    auto dstAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr);
    if (!srcAddrSpaceAttr) {
      return op.emitOpError("cast src memory space attr failed!");
    }
    if (!dstAddrSpaceAttr) {
      return op.emitOpError("cast dst memory space attr failed!");
    }

    auto srcAddrSpace = srcAddrSpaceAttr.getAddressSpace();
    auto dstAddrSpace = dstAddrSpaceAttr.getAddressSpace();

    static DenseSet<std::pair<AddressSpace, AddressSpace>> kCopySupported{
        {std::make_pair(AddressSpace::UB, AddressSpace::UB)},
        {std::make_pair(AddressSpace::GM, AddressSpace::L1)},
        {std::make_pair(AddressSpace::GM, AddressSpace::UB)},
        {std::make_pair(AddressSpace::UB, AddressSpace::GM)},
        {std::make_pair(AddressSpace::UB, AddressSpace::L1)},
    };
    auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
    if (hacc::utils::isAscend910_95(moduleOp))
      kCopySupported.insert(
          {std::make_pair(AddressSpace::UB, AddressSpace::L1)});
    if (!kCopySupported.count(std::make_pair(srcAddrSpace, dstAddrSpace))) {
      auto srcStr = stringifyAddressSpace(srcAddrSpace).str();
      auto dstStr = stringifyAddressSpace(dstAddrSpace).str();
      return op.emitOpError()
             << "Unsupported copy from " << srcStr << " to " << dstStr << "!";
    }
  }

  return success();
}

static LogicalResult checkCopyOpTensor(CopyOp &op) {
  ShapedType dstOperType = op.getDstOperandType();
  RankedTensorType resTensorType = op.getResultTensor().getType();
  if (dstOperType.getElementType() != resTensorType.getElementType()) {
    return op.emitOpError(
        "element types of dst src and res should be the same!");
  }

  if (!resTensorType.hasRank()) {
    return op.emitOpError("res should have a known number of dimensions!");
  }

  if (resTensorType.getRank() != dstOperType.getRank()) {
    return op.emitOpError("res and dst should have the same dimensions!");
  }

  auto resShape = resTensorType.getShape();
  if (!op.getPadMode() &&
      failed(verifyCompatibleShape(resShape, dstOperType.getShape()))) {
    return op.emitOpError(
        "if pad_mode is not set, res and dst shape should be the same!");
  }

  return success();
}

static LogicalResult checkCopyOpMixTensorAndMemRef(CopyOp &op) {
  ShapedType dstOperType = op.getDstOperandType();
  auto resultTensor = op.getResultTensor();
  if (resultTensor) {
    RankedTensorType resTensorType = resultTensor.getType();
    if (dstOperType.getElementType() != resTensorType.getElementType()) {
      return op.emitOpError(
          "element types of dst src and res should be the same!");
    }

    if (!resTensorType.hasRank()) {
      return op.emitOpError("res should have a known number of dimensions!");
    }

    if (resTensorType.getRank() != dstOperType.getRank()) {
      return op.emitOpError("res and dst should have the same dimensions!");
    }

    auto resShape = resTensorType.getShape();
    if (!op.getPadMode() &&
        failed(verifyCompatibleShape(resShape, dstOperType.getShape()))) {
      return op.emitOpError(
          "if pad_mode is not set, res and dst shape should be the same!");
    }
  }

  // check dst memref
  auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
  auto dstMemSpaceAttr = dstMemRefType.getMemorySpace();
  // As infer memscope is supported, memscope is not required.
  // But if memscope exists, only support gm/ub.
  if (dstMemSpaceAttr) {
    auto dstAddrSpaceAttr = dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr);
    if (!dstAddrSpaceAttr) {
      return success();
    }

    auto dstAddrSpace = dstAddrSpaceAttr.getAddressSpace();

    static DenseSet<AddressSpace> kCopySupported{
        AddressSpace::UB,
        AddressSpace::L1,
    };

    if (!kCopySupported.count(dstAddrSpace)) {
      auto dstStr = stringifyAddressSpace(dstAddrSpace).str();
      return op.emitOpError() << "Unsupported copy to " << dstStr << "!";
    }
  }

  return success();
}

void CopyOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange res, Value src, Value dst) {
  build(odsBuilder, odsState, res, src, dst, /*pad_mode=*/nullptr,
        /*pad_value=*/nullptr, /*collapse_reassociation=*/nullptr,
        /*pre_alloc=*/nullptr);
}

void CopyOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

LogicalResult CopyOp::verify() {
  // check element type of src and dst
  ShapedType srcOperType = getSrcOperandType();
  ShapedType dstOperType = getDstOperandType();
  Type srcType = srcOperType.getElementType();

  auto moduleOp =
      this->getOperation()->template getParentOfType<mlir::ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !(hacc::utils::isAscend910_95(moduleOp) ||
        hacc::utils::isRegBasedArch(moduleOp)) &&
      (llvm::isa<mlir::Float8E4M3FNType>(srcType) ||
       llvm::isa<mlir::Float8E5M2Type>(srcType)))
    return emitOpError("Current hardware doesn't support fp8 type");
  if (srcOperType.getElementType() != dstOperType.getElementType()) {
    return emitOpError("element types of dst and src should be the same!");
  }

  // check rank of src dst
  if (!srcOperType.hasRank() || !dstOperType.hasRank()) {
    return emitOpError("src and dst should have a known number of dimensions!");
  }

  auto srcShape = srcOperType.getShape();
  auto dstShape = dstOperType.getShape();
  if (srcOperType.getRank() != dstOperType.getRank()) {
    return emitOpError("src and dst should have the same dimensions!");
  }

  // if not set padmode, means dst/src shape is the same
  auto padModeAttr = getPadMode();
  if (!padModeAttr && failed(verifyCompatibleShape(srcShape, dstShape))) {
    return emitOpError(
        "if pad_mode is not set, src and dst shape should be the same!");
  }

  // check pad value
  auto padval = getPadValue();
  if (padModeAttr) {
    PadMode pm = padModeAttr->getPadmode();
    if (pm == PadMode::PadValue && !padval) {
      return emitOpError("if padmode is PadValue, pad_value is required!");
    }
  }

  // check padval dtype
  if (padval && padval.getType() != dstOperType.getElementType()) {
    return emitOpError(
        "dtype of pad_value and element type of dst/src should be the same!");
  }

  // check mem space in case of memref
  if (hasPureBufferSemantics()) {
    return checkCopyOpMemSpace(*this);
  }

  // in case of tensor
  if (hasPureTensorSemantics()) {
    return checkCopyOpTensor(*this);
  }

  // in case of tensor mix memref
  return checkCopyOpMixTensorAndMemRef(*this);
}

SmallVector<ReassociationIndices, 4>
CopyOp::getReassociationIndices(bool isCollapse) {
  if (!isCollapse)
    llvm::report_fatal_error("Unsupported");

  SmallVector<ReassociationIndices, 4> reassociationIndices;
  auto collapseReassociation = getCollapseReassociation();
  if (!collapseReassociation.has_value()) {
    return reassociationIndices;
  }
  for (auto attr : collapseReassociation.value())
    reassociationIndices.push_back(llvm::to_vector<2>(
        llvm::map_range(cast<ArrayAttr>(attr), [&](Attribute indexAttr) {
          return cast<IntegerAttr>(indexAttr).getInt();
        })));
  return reassociationIndices;
}

SmallVector<AffineMap, 4> CopyOp::getReassociationMaps(bool isCollapse) {
  if (!isCollapse)
    llvm::report_fatal_error("Unsupported");

  return getSymbolLessAffineMaps(getReassociationExprs(isCollapse));
}

SmallVector<ReassociationExprs, 4>
CopyOp::getReassociationExprs(bool isCollapse) {
  if (!isCollapse)
    llvm::report_fatal_error("Unsupported");

  return convertReassociationIndicesToExprs(
      getContext(), getReassociationIndices(isCollapse));
}

//===----------------------------------------------------------------------===//
// ND2NZOp
//===----------------------------------------------------------------------===//

void ND2NZOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

void ND2NZOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange res, Value src, Value dst,
                    UnitAttr dst_continuous) {
  build(odsBuilder, odsState, res, src, dst, dst_continuous,
        /*init_out_buffer=*/false,
        /*pad_value=*/nullptr, /*init_condition=*/nullptr,
        /*l2_cache_mode=*/nullptr, /*pre_alloc=*/nullptr);
}

void ND2NZOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange res, Value src, Value dst,
                    UnitAttr dst_continuous, bool init_out_buffer,
                    Value pad_value) {
  build(odsBuilder, odsState, res, src, dst, dst_continuous, init_out_buffer,
        pad_value, /*init_condition=*/nullptr,
        /*l2_cache_mode=*/nullptr, /*pre_alloc=*/nullptr);
}

//===----------------------------------------------------------------------===//
// LoadMXScaleOp
//===----------------------------------------------------------------------===//

void LoadMXScaleOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

//===----------------------------------------------------------------------===//
// NCHW2NC1HWC0Op
//===----------------------------------------------------------------------===//

void NCHW2NC1HWC0Op::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

LogicalResult NCHW2NC1HWC0Op::verify() {
  auto srcType = cast<MemRefType>(getSrc().getType());
  auto dstType = cast<MemRefType>(getDst().getType());
  if (srcType.getRank() != 4)
    return emitOpError("expects a rank-4 NCHW source");
  if (dstType.getRank() != 5)
    return emitOpError("expects a rank-5 NC1HWC0 destination");
  if (srcType.getElementType() != dstType.getElementType())
    return emitOpError("expects source and destination element types to match");

  auto srcSpace = dyn_cast_or_null<AddressSpaceAttr>(srcType.getMemorySpace());
  auto dstSpace = dyn_cast_or_null<AddressSpaceAttr>(dstType.getMemorySpace());
  if (srcSpace && srcSpace.getAddressSpace() != AddressSpace::GM)
    return emitOpError("expects the source to be in GM");
  if (dstSpace && dstSpace.getAddressSpace() != AddressSpace::L1)
    return emitOpError("expects the destination to be in L1");

  int64_t c0Size = mlir::utils::getNumPerBlock(srcType.getElementType());
  int64_t dstC0 = dstType.getDimSize(4);
  if (!ShapedType::isDynamic(dstC0) && dstC0 != c0Size)
    return emitOpError("expects the destination C0 dimension to occupy one "
                       "32-byte block");
  for (int64_t dim : {0, 2, 3}) {
    int64_t srcDim = srcType.getDimSize(dim);
    int64_t dstDim = dstType.getDimSize(dim);
    if (!ShapedType::isDynamic(srcDim) && !ShapedType::isDynamic(dstDim) &&
        srcDim != dstDim)
      return emitOpError("expects source and destination N/H/W dimensions to "
                         "match");
  }

  int64_t groups = getGroups();
  if (groups <= 0)
    return emitOpError("expects groups to be positive");

  int64_t srcChannels = srcType.getDimSize(1);
  int64_t dstChannelBlocks = dstType.getDimSize(1);
  if (!ShapedType::isDynamic(srcChannels) && srcChannels % groups != 0)
    return emitOpError("expects the source channel dimension to be divisible "
                       "by groups");
  if (!ShapedType::isDynamic(dstChannelBlocks) &&
      dstChannelBlocks % groups != 0)
    return emitOpError("expects the destination C1 dimension to be divisible "
                       "by groups");
  if (!ShapedType::isDynamic(srcChannels) &&
      !ShapedType::isDynamic(dstChannelBlocks)) {
    int64_t channelsPerGroup = srcChannels / groups;
    int64_t expectedC1PerGroup = (channelsPerGroup + c0Size - 1) / c0Size;
    if (dstChannelBlocks / groups != expectedC1PerGroup)
      return emitOpError("destination C1 dimension does not match the grouped "
                         "source channels");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// NCHW2C1HWNC0Op
//===----------------------------------------------------------------------===//

void NCHW2C1HWNC0Op::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

LogicalResult NCHW2C1HWNC0Op::verify() {
  auto srcType = cast<MemRefType>(getSrc().getType());
  auto dstType = cast<MemRefType>(getDst().getType());
  if (srcType.getRank() != 4)
    return emitOpError("expects a rank-4 NCHW source");
  if (dstType.getRank() != 5)
    return emitOpError("expects a rank-5 C1HWNC0 destination");
  if (srcType.getElementType() != dstType.getElementType())
    return emitOpError("expects source and destination element types to match");

  auto srcSpace = dyn_cast_or_null<AddressSpaceAttr>(srcType.getMemorySpace());
  auto dstSpace = dyn_cast_or_null<AddressSpaceAttr>(dstType.getMemorySpace());
  if (srcSpace && srcSpace.getAddressSpace() != AddressSpace::GM)
    return emitOpError("expects the source to be in GM");
  if (dstSpace && dstSpace.getAddressSpace() != AddressSpace::L1)
    return emitOpError("expects the destination to be in L1");

  int64_t c0Size = mlir::utils::getNumPerBlock(srcType.getElementType());
  int64_t dstC0 = dstType.getDimSize(4);
  if (!ShapedType::isDynamic(dstC0) && dstC0 != c0Size)
    return emitOpError("expects the destination C0 dimension to occupy one "
                       "32-byte block");

  for (int64_t srcDimIndex : {2, 3}) {
    int64_t dstDimIndex = srcDimIndex - 1;
    int64_t srcDim = srcType.getDimSize(srcDimIndex);
    int64_t dstDim = dstType.getDimSize(dstDimIndex);
    if (!ShapedType::isDynamic(srcDim) && !ShapedType::isDynamic(dstDim) &&
        srcDim != dstDim)
      return emitOpError("expects source and destination H/W dimensions to "
                         "match");
  }

  int64_t srcChannels = srcType.getDimSize(1);
  int64_t dstChannelBlocks = dstType.getDimSize(0);
  if (!ShapedType::isDynamic(srcChannels) &&
      !ShapedType::isDynamic(dstChannelBlocks) &&
      dstChannelBlocks != (srcChannels + c0Size - 1) / c0Size)
    return emitOpError(
        "destination C1 dimension does not match source channels");

  int64_t groups = getGroups();
  if (groups <= 0)
    return emitOpError("expects groups to be positive");
  int64_t srcOutputChannels = srcType.getDimSize(0);
  int64_t dstOutputChannels = dstType.getDimSize(3);
  if (!ShapedType::isDynamic(srcOutputChannels) &&
      srcOutputChannels % groups != 0)
    return emitOpError("expects the source N dimension to be divisible by "
                       "groups");
  if (!ShapedType::isDynamic(dstOutputChannels) &&
      dstOutputChannels % groups != 0)
    return emitOpError("expects the destination N dimension to be divisible "
                       "by groups");
  if (!ShapedType::isDynamic(srcOutputChannels) &&
      !ShapedType::isDynamic(dstOutputChannels)) {
    int64_t outputChannelsPerGroup = srcOutputChannels / groups;
    int64_t expectedOutputChannelsPerGroup =
        CEIL_FACTOR(outputChannelsPerGroup, utils::FRACTAL_BLOCK_NUM);
    if (dstOutputChannels / groups != expectedOutputChannelsPerGroup)
      return emitOpError("destination N dimension does not match the grouped "
                         "and aligned source N dimension");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// FixpipeOp
//===----------------------------------------------------------------------===//

void FixpipeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      FixpipeDMAModeAttr dma_mode,
                      FixpipeDualDstModeAttr dual_dst_mode,
                      FixpipeSubBlockAttr sub_block_idx,
                      FixpipePreQuantModeAttr pre_quant,
                      FixpipePreReluModeAttr pre_relu, BoolAttr channel_split,
                      BoolAttr c0_pad_en, Value quant_scale,
                      AtomicKindAttr atomic_kind) {
  build(odsBuilder, odsState, result, src, dst, /*unit_flag_cond=*/ValueRange{},
        dma_mode, /*dual_dst_mode=*/dual_dst_mode, sub_block_idx, pre_quant,
        pre_relu, channel_split, c0_pad_en, quant_scale,
        /*unit_flag_mode=*/ArrayAttr{}, /*unit_flag_group_id=*/IntegerAttr{},
        atomic_kind);
}

void FixpipeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      Type result, Value src, Value dst,
                      FixpipeDMAModeAttr dma_mode,
                      FixpipeDualDstModeAttr dual_dst_mode,
                      FixpipeSubBlockAttr sub_block_idx,
                      FixpipePreQuantModeAttr pre_quant,
                      FixpipePreReluModeAttr pre_relu, BoolAttr channel_split,
                      BoolAttr c0_pad_en, Value quant_scale,
                      AtomicKindAttr atomic_kind) {
  build(odsBuilder, odsState, result, src, dst, /*unit_flag_cond=*/ValueRange{},
        dma_mode, /*dual_dst_mode=*/dual_dst_mode, sub_block_idx, pre_quant,
        pre_relu, channel_split, c0_pad_en, quant_scale,
        /*unit_flag_mode=*/ArrayAttr{}, /*unit_flag_group_id=*/IntegerAttr{},
        atomic_kind);
}

void FixpipeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  detail::getEffectsImpl(effects, cast<HIVMStructuredOp>(getOperation()));
}

FixpipeOp FixpipeOp::clone(OpBuilder &builder, FixpipeOp fixpipe, Value src,
                           Value dst) {
  return clone(builder, fixpipe, src, dst, {});
}

FixpipeOp FixpipeOp::clone(OpBuilder &builder, FixpipeOp fixpipe, Value src,
                           Value dst, ArrayRef<NamedAttribute> attrOverrides) {
  if (!src)
    src = fixpipe.getSrc();
  if (!dst)
    dst = fixpipe.getDst();

  if (isa<MemRefType>(dst.getType())) {
    // A memref destination has no result tensor: rebuild through the generic
    // ODS builder instead of enumerating fields.
    SmallVector<Value> operands(fixpipe->getOperands());
    operands[fixpipe.getSrcMutable().getOperandNumber()] = src;
    operands[fixpipe.getDstMutable().getOperandNumber()] = dst;
    auto newOp = cast<FixpipeOp>(builder.create<FixpipeOp>(
        fixpipe.getLoc(), TypeRange{}, operands, fixpipe->getAttrs()));
    for (NamedAttribute attr : attrOverrides)
      newOp->setAttr(attr.getName(), attr.getValue());
    return newOp;
  }

  // Replace operands by position: src and dst may be the same SSA value.
  auto clone = cast<FixpipeOp>(builder.clone(*fixpipe));
  clone.getSrcMutable().set(src);
  clone.getDstMutable().set(dst);
  // Keep the copied result type in sync with the new destination.
  if (auto result = clone.getResultTensor())
    result.setType(cast<RankedTensorType>(dst.getType()));
  for (NamedAttribute attr : attrOverrides)
    clone->setAttr(attr.getName(), attr.getValue());
  return clone;
}

enum FixpipeState {
  Init = -1,
  QuantOrActivation = 0,
  End = 1,
};

int FixpipeOp::needFixpipePreFuse() { return FixpipeState::QuantOrActivation; }

bool FixpipeOp::hasStore() {
  Type inputType = getSrc().getType();
  if (!isa<TensorType>(inputType))
    return false;

  Type outputType = getDst().getType();
  return isa<MemRefType>(outputType);
}

int FixpipeOp::getFixpipeState() {
  bool hasStoreOrLayout = hasStore();
  if (hasStoreOrLayout) {
    return FixpipeState::End;
  }

  auto quant = this->getPreQuant();
  bool hasQuant = quant > FixpipePreQuantMode::NO_QUANT;

  auto activation = this->getPreRelu();
  bool hasActivation = activation > FixpipePreReluMode::NO_RELU;

  if (!hasQuant || !hasActivation) {
    return FixpipeState::QuantOrActivation;
  }

  return FixpipeState::Init;
}

void getElidedAttrs(FixpipeOp op,
                    llvm::SmallVector<llvm::StringRef, 2> &elidedAttrs) {
  elidedAttrs.push_back("operandSegmentSizes");
  elidedAttrs.push_back("unit_flag_mode");
  Builder odsBuilder(op.getContext());
  {
    Attribute attr = op.getDmaModeAttr();
    if (attr && (attr == FixpipeDMAModeAttr::get(odsBuilder.getContext(),
                                                 FixpipeDMAMode::NZ2NZ)))
      elidedAttrs.push_back("dma_mode");
  }
  {
    Attribute attr = op.getDualDstModeAttr();
    if (attr &&
        (attr == FixpipeDualDstModeAttr::get(odsBuilder.getContext(),
                                             FixpipeDualDstMode::NO_DUAL)))
      elidedAttrs.push_back("dual_dst_mode");
  }
  {
    Attribute attr = op.getPreQuantAttr();
    if (attr &&
        (attr == FixpipePreQuantModeAttr::get(odsBuilder.getContext(),
                                              FixpipePreQuantMode::NO_QUANT)))
      elidedAttrs.push_back("pre_quant");
  }
  {
    Attribute attr = op.getPreReluAttr();
    if (attr &&
        (attr == FixpipePreReluModeAttr::get(odsBuilder.getContext(),
                                             FixpipePreReluMode::NO_RELU)))
      elidedAttrs.push_back("pre_relu");
  }
  {
    Attribute attr = op.getChannelSplitAttr();
    if (attr && (attr == odsBuilder.getBoolAttr(false)))
      elidedAttrs.push_back("channel_split");
  }
}

/*
FixpipeOp assemblyFormat in HIVMC*
```
  attr-dict
  `ins` `(` $src `:` type($src) `)`
  `outs` `(` $dst `:` type($dst) `)`
  (`quant_scale` `=` $quant_scale^ `:` type($quant_scale) )?
  (`dual_dst_mode` `=` $dual_dst_mode^)?
  (`unit_flag_mode` `(` $unit_flag_mode^ `)` )?
  (`unit_flag_cond` `(` $unit_flag_cond^ `)` )?
  (`->` type($result_tensor)^)?
```
*/
static void printVersion0_2(FixpipeOp &op, OpAsmPrinter &_odsPrinter) {
  ::llvm::SmallVector<::llvm::StringRef, 2> elidedAttrs;
  elidedAttrs.push_back("operandSegmentSizes");
  elidedAttrs.push_back("dual_dst_mode");
  elidedAttrs.push_back("unit_flag_mode");
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getSubBlockIdxAttr();
    if (attr && (attr == ::mlir::hivm::FixpipeSubBlockAttr::get(
                             odsBuilder.getContext(),
                             ::mlir::hivm::FixpipeSubBlock::SUB_BLOCK_0)))
      elidedAttrs.push_back("sub_block_idx");
  }
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getDmaModeAttr();
    if (attr && (attr == ::mlir::hivm::FixpipeDMAModeAttr::get(
                             odsBuilder.getContext(), FixpipeDMAMode::NZ2NZ)))
      elidedAttrs.push_back("dma_mode");
  }
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getDualDstModeAttr();
    if (attr && (attr == ::mlir::hivm::FixpipeDualDstModeAttr::get(
                             odsBuilder.getContext(),
                             ::mlir::hivm::FixpipeDualDstMode::NO_DUAL)))
      elidedAttrs.push_back("dual_dst_mode");
  }
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getPreQuantAttr();
    if (attr &&
        (attr == ::mlir::hivm::FixpipePreQuantModeAttr::get(
                     odsBuilder.getContext(), FixpipePreQuantMode::NO_QUANT)))
      elidedAttrs.push_back("pre_quant");
  }
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getPreReluAttr();
    if (attr &&
        (attr == ::mlir::hivm::FixpipePreReluModeAttr::get(
                     odsBuilder.getContext(), FixpipePreReluMode::NO_RELU)))
      elidedAttrs.push_back("pre_relu");
  }
  {
    ::mlir::Builder odsBuilder(op.getContext());
    ::mlir::Attribute attr = op.getChannelSplitAttr();
    if (attr && (attr == odsBuilder.getBoolAttr(false)))
      elidedAttrs.push_back("channel_split");
  }
  _odsPrinter.printOptionalAttrDict(op->getAttrs(), elidedAttrs);
  _odsPrinter << ' ' << "ins";
  _odsPrinter << "(";
  _odsPrinter << op.getSrc();
  _odsPrinter << ' ' << ":";
  _odsPrinter << ' ';
  {
    auto type = op.getSrc().getType();
    if (auto validType = ::llvm::dyn_cast<::mlir::ShapedType>(type))
      _odsPrinter.printStrippedAttrOrType(validType);
    else
      _odsPrinter << type;
  }
  _odsPrinter << ")";
  _odsPrinter << ' ' << "outs";
  _odsPrinter << "(";
  _odsPrinter << op.getDst();
  _odsPrinter << ' ' << ":";
  _odsPrinter << ' ';
  {
    auto type = op.getDst().getType();
    if (auto validType = ::llvm::dyn_cast<::mlir::ShapedType>(type))
      _odsPrinter.printStrippedAttrOrType(validType);
    else
      _odsPrinter << type;
  }
  _odsPrinter << ")";
  if (Value quantScale = op.getQuantScale()) {
    _odsPrinter << ' ' << "quant_scale" << ' ' << "=" << ' ';
    _odsPrinter << quantScale << ' ' << ":" << ' ';
    _odsPrinter << quantScale.getType();
  }
  if (op.getDualDstModeAttr()) {
    _odsPrinter << ' ' << "dual_dst_mode";
    _odsPrinter << ' ' << "=";
    _odsPrinter << ' ';
    _odsPrinter.printStrippedAttrOrType(op.getDualDstModeAttr());
  }
  if (op.getUnitFlagModeAttr()) {
    _odsPrinter << ' ' << "unit_flag_mode";
    _odsPrinter << "(";
    _odsPrinter.printAttributeWithoutType(op.getUnitFlagModeAttr());
    _odsPrinter << ")";
  }
  if (!op.getUnitFlagCond().empty()) {
    _odsPrinter << ' ' << "unit_flag_cond";
    _odsPrinter << "(";
    _odsPrinter << op.getUnitFlagCond();
    _odsPrinter << ")";
  }
  if (op.getResultTensor()) {
    _odsPrinter << ' ' << "->";
    _odsPrinter << ' ';
    _odsPrinter << (op.getResultTensor() ? ::llvm::ArrayRef<::mlir::Type>(
                                               op.getResultTensor().getType())
                                         : ::llvm::ArrayRef<::mlir::Type>());
  }
}

void FixpipeOp::print(OpAsmPrinter &p) {
    printVersion0_2(*this, p);
}

/*
generated with the following assemblyFormat
```
  attr-dict
  `ins` `(` $src `:` type($src) `)`
  `outs` `(` $dst `:` type($dst) `)`
  (`quant_scale` `=` $quant_scale^ `:` type($quant_scale) )?
  (`dual_dst_mode` `=` $dual_dst_mode^)?
  (`unit_flag_mode` `(` $unit_flag_mode^ `)` )?
  (`unit_flag_cond` `(` $unit_flag_cond^ `)` )?
  (`->` type($result_tensor)^)?
```
Supported  `{enable_nz2nd}` for backward compatibility
TODO: Support `unit_flag_mode[$unit_flag_mode, $unit_flag_cond]`
*/
ParseResult FixpipeOp::parse(::mlir::OpAsmParser &parser,
                             ::mlir::OperationState &result) {
  ::mlir::OpAsmParser::UnresolvedOperand srcRawOperand{};
  ::llvm::ArrayRef<::mlir::OpAsmParser::UnresolvedOperand> srcOperands(
      &srcRawOperand, 1);
  ::llvm::SMLoc srcOperandsLoc;
  (void)srcOperandsLoc;
  ::mlir::Type srcRawType{};
  ::llvm::ArrayRef<::mlir::Type> srcTypes(&srcRawType, 1);
  ::mlir::OpAsmParser::UnresolvedOperand dstRawOperand{};
  ::llvm::ArrayRef<::mlir::OpAsmParser::UnresolvedOperand> dstOperands(
      &dstRawOperand, 1);
  ::llvm::SMLoc dstOperandsLoc;
  (void)dstOperandsLoc;
  ::mlir::Type dstRawType{};
  ::llvm::ArrayRef<::mlir::Type> dstTypes(&dstRawType, 1);
  ::llvm::SmallVector<::mlir::OpAsmParser::UnresolvedOperand, 1>
      quantScaleOperands;
  ::llvm::SmallVector<::mlir::Type, 1> quantScaleTypes;
  ::llvm::SMLoc quantScaleOperandsLoc;
  ::mlir::hivm::FixpipeDualDstModeAttr dual_dst_modeAttr;
  ::mlir::ArrayAttr unit_flag_modeAttr;
  ::llvm::SmallVector<::mlir::OpAsmParser::UnresolvedOperand, 4>
      unit_flag_condOperands;
  ::llvm::SMLoc unit_flag_condOperandsLoc;
  (void)unit_flag_condOperandsLoc;
  ::llvm::SmallVector<::mlir::Type, 1> result_tensorTypes;
  {
    auto loc = parser.getCurrentLocation();
    (void)loc;
    if (parser.parseOptionalAttrDict(result.attributes))
      return ::mlir::failure();
    if (failed(verifyInherentAttrs(result.name, result.attributes, [&]() {
          return parser.emitError(loc)
                 << "'" << result.name.getStringRef() << "' op ";
        })))
      return ::mlir::failure();
    // backward compatibility support
    for (auto attr : result.attributes) {
      auto name = attr.getName();
      if (name == "enable_nz2nd") {
        result.attributes.erase(name);
        Builder odsBuilder(parser.getContext());
        result.attributes.append(
            FixpipeDMAModeAttr::getMnemonic(),
            FixpipeDMAModeAttr::get(odsBuilder.getContext(),
                                    FixpipeDMAMode::NZ2ND));
      }
    }
  }
  if (parser.parseKeyword("ins"))
    return ::mlir::failure();
  if (parser.parseLParen())
    return ::mlir::failure();

  srcOperandsLoc = parser.getCurrentLocation();
  if (parser.parseOperand(srcRawOperand))
    return ::mlir::failure();
  if (parser.parseColon())
    return ::mlir::failure();

  {
    ::mlir::ShapedType type;
    if (parser.parseCustomTypeWithFallback(type))
      return ::mlir::failure();
    srcRawType = type;
  }
  if (parser.parseRParen())
    return ::mlir::failure();
  if (parser.parseKeyword("outs"))
    return ::mlir::failure();
  if (parser.parseLParen())
    return ::mlir::failure();

  dstOperandsLoc = parser.getCurrentLocation();
  if (parser.parseOperand(dstRawOperand))
    return ::mlir::failure();
  if (parser.parseColon())
    return ::mlir::failure();

  {
    ::mlir::ShapedType type;
    if (parser.parseCustomTypeWithFallback(type))
      return ::mlir::failure();
    dstRawType = type;
  }
  if (parser.parseRParen())
    return ::mlir::failure();
  if (::mlir::succeeded(parser.parseOptionalKeyword("quant_scale"))) {
    if (parser.parseEqual())
      return ::mlir::failure();
    quantScaleOperandsLoc = parser.getCurrentLocation();
    quantScaleOperands.emplace_back();
    if (parser.parseOperand(quantScaleOperands.back()) || parser.parseColon())
      return ::mlir::failure();
    quantScaleTypes.emplace_back();
    if (parser.parseType(quantScaleTypes.back()))
      return ::mlir::failure();
  }
  if (::mlir::succeeded(parser.parseOptionalKeyword("dual_dst_mode"))) {
    if (parser.parseEqual())
      return ::mlir::failure();

    if (parser.parseCustomAttributeWithFallback(dual_dst_modeAttr,
                                                ::mlir::Type{})) {
      return ::mlir::failure();
    }
    if (dual_dst_modeAttr)
      result.getOrAddProperties<FixpipeOp::Properties>().dual_dst_mode =
          dual_dst_modeAttr;
  }
  if (::mlir::succeeded(parser.parseOptionalKeyword("unit_flag_mode"))) {
    if (parser.parseLParen())
      return ::mlir::failure();

    if (parser.parseCustomAttributeWithFallback(
            unit_flag_modeAttr,
            parser.getBuilder().getType<::mlir::NoneType>())) {
      return ::mlir::failure();
    }
    if (unit_flag_modeAttr)
      result.getOrAddProperties<FixpipeOp::Properties>().unit_flag_mode =
          unit_flag_modeAttr;
    if (parser.parseRParen())
      return ::mlir::failure();
  }
  if (::mlir::succeeded(parser.parseOptionalKeyword("unit_flag_cond"))) {
    if (parser.parseLParen())
      return ::mlir::failure();

    unit_flag_condOperandsLoc = parser.getCurrentLocation();
    if (parser.parseOperandList(unit_flag_condOperands))
      return ::mlir::failure();
    if (parser.parseRParen())
      return ::mlir::failure();
  }
  if (::mlir::succeeded(parser.parseOptionalArrow())) {

    {
      ::mlir::Type optionalType;
      ::mlir::OptionalParseResult parseResult =
          parser.parseOptionalType(optionalType);
      if (parseResult.has_value()) {
        if (failed(*parseResult))
          return ::mlir::failure();
        result_tensorTypes.push_back(optionalType);
      }
    }
  }
  ::mlir::Type odsBuildableType0 = parser.getBuilder().getIntegerType(1);
  result.addTypes(result_tensorTypes);
  if (parser.resolveOperands(srcOperands, srcTypes, srcOperandsLoc,
                             result.operands))
    return ::mlir::failure();
  if (parser.resolveOperands(dstOperands, dstTypes, dstOperandsLoc,
                             result.operands))
    return ::mlir::failure();
  if (parser.resolveOperands(unit_flag_condOperands, odsBuildableType0,
                             unit_flag_condOperandsLoc, result.operands))
    return ::mlir::failure();
  if (parser.resolveOperands(quantScaleOperands, quantScaleTypes,
                             quantScaleOperandsLoc, result.operands))
    return ::mlir::failure();
  // AttrSizedOperandSegments / Properties: must match ODS-generated build()
  // (src, dst, unit_flag_cond variadic, optional quant_scale).
  ::llvm::copy(::llvm::ArrayRef<int32_t>(
                   {1, 1, static_cast<int32_t>(unit_flag_condOperands.size()),
                    static_cast<int32_t>(quantScaleOperands.size())}),
               result.getOrAddProperties<FixpipeOp::Properties>()
                   .operandSegmentSizes.begin());
  return ::mlir::success();
}

// AIV sub-block count of the enclosing function: the vector part of its CV
// ratio. Returns std::nullopt when neither hivm.core_ratio nor the target is
// known, so the caller skips the check.
static std::optional<int64_t> getAivSubBlockNum(func::FuncOp func) {
  if (!func)
    return std::nullopt;
  if (auto ratio = getCoreRatioAttr(func)) {
    int32_t vector = ratio.getVector();
    // 1:0 (valid) keeps sub-block 0 legal.
    return vector > 0 ? vector : 1;
  }
  auto moduleOp = func->getParentOfType<ModuleOp>();
  if (!moduleOp)
    return std::nullopt;
  auto targetDevice = hacc::utils::getTargetDevice(moduleOp);
  if (!targetDevice)
    return std::nullopt;
  if (auto ratio = hacc::utils::getDefaultCoreRatio(*targetDevice))
    return ratio->second;
  return std::nullopt;
}

LogicalResult L12UBOp::verify() {
  const int64_t subBlockIdx = getSubBlockIdx();
  if (subBlockIdx < 0)
    return emitOpError() << "sub_block_idx must be non-negative, got "
                         << subBlockIdx;
  return success();
}

LogicalResult
L12UBOp::verifyCapability(llvm::function_ref<InFlightDiagnostic()> emit) {
  const int64_t subBlockIdx = getSubBlockIdx();
  auto func = (*this)->getParentOfType<func::FuncOp>();
  if (auto subBlockNum = getAivSubBlockNum(func);
      subBlockNum && subBlockIdx >= *subBlockNum)
    return emit() << "sub_block_idx must be in [0, " << *subBlockNum
                  << ") for this function's CV ratio, got " << subBlockIdx;
  return success();
}

LogicalResult FixpipeOp::verify() {
  // Target support for DMA mode, address space, channel_split, quant_scale,
  // and dual_dst_mode is the Fixpipe capability profile, checked by
  // hivm-verify-capability. This verifier keeps the target-independent
  // contracts.
  Type srcElementType = getElementTypeOrSelf(getSrc().getType());
  Type dstElementType = getElementTypeOrSelf(getDst().getType());
  if (failed(verifyFixpipePreQuantSignature(getPreQuant(), srcElementType,
                                            dstElementType,
                                            [&] { return emitOpError(); })))
    return failure();

  // The generated signature covers element types, not the scale operand.
  Value scale = getQuantScale();
  if (scale && getPreQuant() == FixpipePreQuantMode::NO_QUANT &&
      srcElementType.isInteger(32) && dstElementType.isF16())
    return emitOpError("scaled i32-to-f16 requires explicit DEQF16");
  if (getPreQuant() == FixpipePreQuantMode::DEQF16 &&
      (!scale || !isa<Float16Type, BFloat16Type, Float32Type>(scale.getType())))
    return emitOpError("DEQF16 requires an f16, bf16 or f32 quant_scale");

  // Reject atomic kinds that the write path cannot express instead of
  // failing during lowering.
  if (std::optional<AtomicKind> atomicKind = getAtomicKind();
      atomicKind && *atomicKind != AtomicKind::NONE &&
      *atomicKind != AtomicKind::ADD && *atomicKind != AtomicKind::MAX &&
      *atomicKind != AtomicKind::MIN) {
    return emitOpError("atomic_kind must be none, add, max or min, but got ")
           << stringifyAtomicKind(*atomicKind);
  }

  auto dualDstModeAttr = getDualDstModeAttr();
  if (dualDstModeAttr &&
      dualDstModeAttr.getDualDstMode() != FixpipeDualDstMode::NO_DUAL &&
      getSubBlockIdxAttr()) {
    return emitOpError(
        "sub_block_idx must not be set when dual_dst_mode is enabled!");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// AtomicCasOp
//===----------------------------------------------------------------------===//
void AtomicCasOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (auto &op : getSrcMutable()) {
    if (!isa<MemRefType>(op.get().getType())) {
      continue;
    }
    effects.emplace_back(MemoryEffects::Read::get(), &op,
                         SideEffects::DefaultResource::get());
  }
  if (isa<MemRefType>(getDst().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDstMutable(),
                         SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                         SideEffects::DefaultResource::get());
  }
}

//===----------------------------------------------------------------------===//
// AtomicXchgOp
//===----------------------------------------------------------------------===//
void AtomicXchgOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // A Read on src keeps the new-value alloc alive in memref-dse. Without it,
  // eraseDeadAllocAndStores treats this zero-result op as a non-read and
  // deletes the exchange together with the alloc. The Write on dst keeps the
  // GM update from being dropped as a read-only dead op.
  if (isa<MemRefType>(getSrc().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                         SideEffects::DefaultResource::get());
  }
  if (isa<MemRefType>(getDst().getType())) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDstMutable(),
                         SideEffects::DefaultResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                         SideEffects::DefaultResource::get());
  }
  for (OpOperand &maskOperand : getMaskMutable()) {
    if (isa<MemRefType>(maskOperand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &maskOperand,
                           SideEffects::DefaultResource::get());
  }
}
