//===- HIVMVector.cpp - HIVM Vector ops implementation --------------------===//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/AlignBuffer/Util.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include <algorithm>
#include <limits>
#include <sstream>
#include <utility>

using namespace mlir;
using namespace mlir::hivm;

#define GET_OP_CLASSES
#include "bishengir/Dialect/HIVM/IR/HIVMVectorOps.cpp.inc"

namespace {
template <typename HIVMOP> LogicalResult verifyCumOp(HIVMOP op) {
  ArrayRef<int64_t> cumDims = op.getCumDims();
  ShapedType srcType = cast<ShapedType>(op.getSrc().getType());
  if (cumDims.empty()) {
    return op.emitOpError() << "have empty cum dims array";
  }
  if (static_cast<int64_t>(cumDims.size()) > srcType.getRank()) {
    return op.emitOpError() << "have too many indices in the cum dims array";
  }

  ShapedType dstType = cast<ShapedType>(op.getDst().getType());
  std::set<int64_t> cumDimSet;
  for (int64_t idx : cumDims) {
    if (idx < 0 || idx >= dstType.getRank()) {
      return op.emitOpError()
             << "have invalid index '" << idx << "' inside cum dims array";
    }
    if (cumDimSet.find(idx) != cumDimSet.end()) {
      return op.emitOpError()
             << "have duplicate index '" << idx << "' inside cum dims array";
    }
    cumDimSet.insert(idx);
  }

  if (cumDimSet.size() > 1) {
    return op.emitOpError() << "have more than one cumulative dims";
  }
  return success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Binary/Unary Op build
//===----------------------------------------------------------------------===//

#define ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(OP_NAME)          \
  void OP_NAME::build(OpBuilder &odsBuilder, OperationState &odsState,         \
                      TypeRange result, ValueRange src, ValueRange dst,        \
                      DenseI64ArrayAttr transpose,                             \
                      DenseI64ArrayAttr broadcast) {                           \
    build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,     \
          transpose, broadcast);                                               \
  }

// Vector Binary Op
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VAddOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VMulOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VAndOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VOrOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VSubOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VShLOp)
// Vector Unary Op
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VNotOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VAbsOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VLnOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VReluOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VExpOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VRsqrtOp)
ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF(VRecOp)
#undef ENABLE_VECTOR_BINARY_AND_UNARY_OP_BUILD_WITH_TMPBUFF

//===----------------------------------------------------------------------===//
// VSqrtOp
//===----------------------------------------------------------------------===//

void VSqrtOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange result, ValueRange src, ValueRange dst,
                    DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/Value(),
        /*isHP=*/BoolAttr(), transpose, broadcast);
}

//===----------------------------------------------------------------------===//
// VMaxOp
//===----------------------------------------------------------------------===//

void VMaxOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   bool isSigned, DenseI64ArrayAttr transpose,
                   DenseI64ArrayAttr broadcast) {
  if (!transpose)
    transpose = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});
  if (!broadcast)
    broadcast = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});

  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/Value(),
        isSigned, transpose, broadcast);
}

//===----------------------------------------------------------------------===//
// VMinOp
//===----------------------------------------------------------------------===//

void VMinOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   bool isSigned, DenseI64ArrayAttr transpose,
                   DenseI64ArrayAttr broadcast) {
  if (!transpose)
    transpose = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});
  if (!broadcast)
    broadcast = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});

  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/Value(),
        isSigned, transpose, broadcast);
}

//===----------------------------------------------------------------------===//
// VDivOp
//===----------------------------------------------------------------------===//

void VDivOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   bool isSigned, bool isHP, ArrayRef<int64_t> transpose,
                   ArrayRef<int64_t> broadcast) {
  auto transposeAttr = odsBuilder.getDenseI64ArrayAttr(transpose);
  auto broadcastAttr = odsBuilder.getDenseI64ArrayAttr(broadcast);
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/Value(),
        isSigned, isHP, transposeAttr, broadcastAttr);
}

//===----------------------------------------------------------------------===//
// VShROp
//===----------------------------------------------------------------------===//

void VShROp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   BoolAttr round, DenseI64ArrayAttr transpose,
                   DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr, round,
        transpose, broadcast);
}

void VShROp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   BoolAttr is_signed, BoolAttr round,
                   DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        is_signed, round, transpose, broadcast);
}

//===----------------------------------------------------------------------===//
// VBrcOp
//===----------------------------------------------------------------------===//

void VBrcOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, Value src, Value dst,
                   DenseI64ArrayAttr broadcast_dims) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        broadcast_dims);
}

void VBrcOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, Value src, Value dst) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        ArrayRef<int64_t>{});
}

LogicalResult VBrcOp::verify() {
  // tmpBuf can be null
  auto tmpBuf = getTempBuffer();
  Type srcElemType = getElementTypeOrSelf(getSrc().getType());

  auto moduleOp =
      this->getOperation()->template getParentOfType<mlir::ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !(hacc::utils::isAscend910_95(moduleOp) ||
        hacc::utils::isRegBasedArch(moduleOp)) &&
      (llvm::isa<mlir::Float8E4M3FNType>(srcElemType) ||
       llvm::isa<mlir::Float8E5M2Type>(srcElemType)))
    return emitOpError("Current hardware doesn't support fp8 type");

  if (tmpBuf && tmpBuf.getType().getShape().size() != 1) {
    return emitOpError() << "temp_buffer'rank should be one";
  }

  ArrayRef<int64_t> brcDims = this->getBroadcastDims();

  if (ShapedType srcVecType = dyn_cast<ShapedType>(getSrc().getType())) {
    // src is vector type
    if (brcDims.empty()) {
      return emitOpError() << "have empty broadcast dims array";
    }
    if (static_cast<int64_t>(brcDims.size()) > srcVecType.getRank()) {
      return emitOpError()
             << "have too many indices in the broadcast dims array";
    }

    for (int64_t idx : brcDims) {
      if (idx < 0 || idx >= srcVecType.getRank()) {
        return emitOpError() << "have invalid index '" << idx
                             << "' inside broadcast dims array";
      }
      if (srcVecType.getDimSize(idx) != 1) {
        return emitOpError() << "invalid source vector shape, 'SrcVecDim["
                             << idx << "]' != 1\n";
      }
    }
  } else {
    // src is scalar type
    if (!brcDims.empty()) {
      return emitOpError("broadcast dims must be empty for scalar src");
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// VCastOp
//===----------------------------------------------------------------------===//

void VCastOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange result, ValueRange src, ValueRange dst,
                    hivm::RoundModeAttr round_mode, hivm::TypeFnAttr cast,
                    DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        round_mode, cast, transpose, broadcast);
}

void VCastOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange result, ValueRange src, ValueRange dst,
                    hivm::RoundMode round_mode, hivm::TypeFn cast,
                    ArrayRef<int64_t> transpose, ArrayRef<int64_t> broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        round_mode, cast, transpose, broadcast);
}

std::string VCastOp::getCastName(bool withMode) {
  std::string castName = "";
  ShapedType srcVcastType = cast<ShapedType>(getSingleSrc().getType());
  ShapedType dstVcastType = cast<ShapedType>(getSingleDst().getType());
  auto srcElemType = srcVcastType.getElementType();
  auto dstElemType = dstVcastType.getElementType();
  hivm::TypeFn srcCast = getCast();
  hivm::TypeFn dstCast = getCast();
  if (srcElemType.isInteger() && dstElemType.isInteger()) {
    if (auto mode = (*this)->getAttrOfType<hivm::UnsignedModeAttr>(
            hivm::UnsignedModeAttr::name);
        mode && mode.getValue() != hivm::UnsignedMode::SI2SI) {
      srcCast = mode.getValue() == hivm::UnsignedMode::UI2SI ||
                        mode.getValue() == hivm::UnsignedMode::UI2UI
                    ? hivm::TypeFn::cast_unsigned
                    : hivm::TypeFn::cast_signed;
      dstCast = mode.getValue() == hivm::UnsignedMode::SI2UI ||
                        mode.getValue() == hivm::UnsignedMode::UI2UI
                    ? hivm::TypeFn::cast_unsigned
                    : hivm::TypeFn::cast_signed;
    }
  }
  castName.append(util::getTypeName(this->getLoc(), srcElemType, srcCast));
  castName.append("_to_");
  castName.append(util::getTypeName(this->getLoc(), dstElemType, dstCast));
  if (withMode) {
    castName.append("_");
    castName.append(stringifyRoundMode((*this).getRoundMode()));
    castName.append("mode");
  }
  return castName;
}

LogicalResult VCastOp::verify() {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  if (getRoundMode() == hivm::RoundMode::HYBRID &&
      !isa<HiFloat8Type>(getElementTypeOrSelf(getSingleDst().getType())))
    return emitOpError("HYBRID rounding requires a HiFloat8 result");
#endif
  /// considering cast f32 to f16 and cast f16 to i8 both support
  /// round/rint/floor/ceil/trunc modes, so cast f32 to i8 supports these
  /// modes.
  /// considering cast i4 to i16 only supports rint, so cast i4 to i8 only
  /// supports rint mode.
  /// Keep verifier-only cast whitelists aligned with real lowering support.
  /// These two unsigned i8 <-> i16 entries (uint8_t_to_uint16_t_rintmode and
  /// uint16_t_to_uint8_t_truncwithoverflowmode) rely on NormalizeCastLowering
  /// to rewrite the path after VCastOp verification succeeds.

  static const std::set<std::string> kRegBasedSoftCasts{
      "int32_t_to_uint8_t_truncmode",
      "double_to_float_rintmode",
      "float_to_bool_truncmode",
      "float_to_int8_t_roundmode",
      "float_to_int8_t_rintmode",
      "float_to_int8_t_floormode",
      "float_to_int8_t_ceilmode",
      "float_to_int8_t_truncmode",
      "int8_t_to_float_truncmode",
      "float_to_int16_t_truncwithoverflowmode",
      "float_to_int32_t_truncwithoverflowmode",
      "float_to_float8_e5m2_t_rintmode",
      "bfloat16_t_to_bool_rintmode",
      "int4_t_to_int8_t_rintmode",
      "half_to_bool_rintmode",
      "float_to_bool_rintmode",
      "int8_t_to_bool_rintmode",
      "int16_t_to_bool_rintmode",
      "int32_t_to_bool_rintmode",
      "int64_t_to_bool_rintmode",
      "bool_to_int8_t_rintmode",
      "bool_to_uint8_t_rintmode",
      "bool_to_float_rintmode",
      "bool_to_half_rintmode",
      "bool_to_float_truncmode",
      "bool_to_half_truncmode",
      "bool_to_bfloat16_t_truncmode",
      "bool_to_int16_t_rintmode",
      "bool_to_int32_t_rintmode",
      "bool_to_uint16_t_rintmode",
      "bool_to_uint32_t_rintmode",
      "bool_to_bfloat16_t_rintmode",
      "bool_to_int64_t_rintmode",
      "half_to_half_ceilmode",
      "half_to_half_floormode",
      "bfloat16_t_to_bfloat16_t_ceilmode",
      "bfloat16_t_to_bfloat16_t_floormode",
      "int16_t_to_int32_t_rintmode",
      "int8_t_to_int32_t_rintmode",
      "int8_t_to_int16_t_rintmode",
      "int8_t_to_bfloat16_t_rintmode",
      "int8_t_to_int16_t_roundmode",
      "int8_t_to_half_roundmode",
      "int32_t_to_int64_t_roundmode",
      "int32_t_to_int8_t_truncwithoverflowmode",
      "int32_t_to_int8_t_truncmode",
      "int16_t_to_int8_t_truncwithoverflowmode",
      "int16_t_to_int8_t_truncmode",
      "int32_t_to_int16_t_truncwithoverflowmode",
      "int64_t_to_int32_t_truncwithoverflowmode",
      "int64_t_to_int8_t_truncwithoverflowmode",
      "int64_t_to_int16_t_rintmode",
      "int64_t_to_int8_t_rintmode",
      "int64_t_to_half_truncmode",
      "uint32_t_to_uint8_t_truncmode",
      "uint32_t_to_uint16_t_truncmode",
      "uint32_t_to_float_rintmode",
      "uint32_t_to_bfloat16_t_rintmode",
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
      "float_to_hifloat8_t_roundmode",
      "float_to_hifloat8_t_hybridmode",
      "half_to_hifloat8_t_roundmode",
      "half_to_hifloat8_t_hybridmode",
      "hifloat8_t_to_float_roundmode",
      "hifloat8_t_to_float_rintmode",
      "hifloat8_t_to_half_roundmode",
      "hifloat8_t_to_half_rintmode",
#endif
      "float_to_float8_e4m3_t_rintmode",
      "uint8_t_to_uint16_t_rintmode",
      "uint16_t_to_uint8_t_truncwithoverflowmode",
      "uint8_t_to_uint32_t_rintmode",
      "uint16_t_to_uint32_t_rintmode",
      "uint16_t_to_float_rintmode",
      "uint16_t_to_float_truncmode",
      "float_to_uint64_t_truncmode",
      "uint64_t_to_float_rintmode",
      "uint32_t_to_uint64_t_rintmode",
      "float8_e4m3_t_to_float_rintmode",
      "float8_e5m2_t_to_float_rintmode",
      "int32_t_to_int16_t_truncmode"};

  static const std::set<std::string> kMemBasedSoftCasts{
      "double_to_float_rintmode",
      "float_to_int8_t_roundmode",
      "float_to_int8_t_rintmode",
      "float_to_int8_t_floormode",
      "float_to_int8_t_ceilmode",
      "float_to_int8_t_truncmode",
      "int4_t_to_int8_t_rintmode",
      "int8_t_to_bool_rintmode",
      "int16_t_to_bool_rintmode",
      "int32_t_to_bool_rintmode",
      "bool_to_int8_t_rintmode",
      "bool_to_float_rintmode",
      "bool_to_half_rintmode",
      "bool_to_int32_t_rintmode",
      "bool_to_float_truncmode",
      "bool_to_half_truncmode",
      "bool_to_bfloat16_t_truncmode",
      "bool_to_int16_t_rintmode",
      "bool_to_int32_t_rintmode",
      "bool_to_uint16_t_rintmode",
      "bool_to_uint32_t_rintmode",
      "bool_to_bfloat16_t_rintmode",
      "half_to_half_ceilmode",
      "half_to_half_floormode",
      "bfloat16_t_to_bfloat16_t_ceilmode",
      "bfloat16_t_to_bfloat16_t_floormode",
      "int16_t_to_int32_t_rintmode",
      "int8_t_to_int32_t_rintmode",
      "int8_t_to_int16_t_rintmode",
      "int32_t_to_int8_t_truncwithoverflowmode",
      "int16_t_to_int8_t_truncwithoverflowmode",
      "int32_t_to_int16_t_truncwithoverflowmode",
      "int64_t_to_int32_t_truncwithoverflowmode"};

  ModuleOp moduleOp = getOperation()->getParentOfType<ModuleOp>();
  bool isRegBased = moduleOp && hacc::utils::isRegBasedArch(moduleOp);
  const auto &softSupportedCast =
      isRegBased ? kRegBasedSoftCasts : kMemBasedSoftCasts;

  std::string castNameWithMode = getCastName(true);
  // check whether supports the cast operation.
  if (!HWSupportedCast.count(castNameWithMode) &&
      !softSupportedCast.count(castNameWithMode)) {
    return emitOpError() << "currently don't support cast " << castNameWithMode;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// VReduceOp
//===----------------------------------------------------------------------===//

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      hivm::ReduceOpAttr arith, DenseI64ArrayAttr reduce_dims) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr, arith,
        /*unsigned_src=*/BoolAttr(),
        /*tie_break_left=*/BoolAttr(), reduce_dims,
        /*indices=*/nullptr);
}

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      hivm::ReduceOpAttr arith, DenseI64ArrayAttr reduce_dims,
                      Value indices) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr, arith,
        /*unsigned_src=*/BoolAttr(),
        /*tie_break_left=*/BoolAttr(), reduce_dims, indices);
}

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      Value temp_buffer, hivm::ReduceOpAttr arith,
                      DenseI64ArrayAttr reduce_dims) {
  build(odsBuilder, odsState, result, src, dst, temp_buffer, arith,
        /*unsigned_src=*/BoolAttr(),
        /*tie_break_left=*/BoolAttr(), reduce_dims, /*indices=*/nullptr);
}

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      Value temp_buffer, hivm::ReduceOpAttr arith,
                      DenseI64ArrayAttr reduce_dims, Value indices) {
  build(odsBuilder, odsState, result, src, dst, temp_buffer, arith,
        /*unsigned_src=*/BoolAttr(),
        /*tie_break_left=*/BoolAttr(), reduce_dims, indices);
}

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      hivm::ReduceOpAttr arith, BoolAttr unsignedSrc,
                      DenseI64ArrayAttr reduce_dims) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr, arith,
        unsignedSrc, /*tie_break_left=*/nullptr, reduce_dims,
        /*indices=*/nullptr);
}

void VReduceOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, ValueRange dst,
                      hivm::ReduceOpAttr arith, BoolAttr unsignedSrc,
                      BoolAttr tieBreakLeft, DenseI64ArrayAttr reduce_dims) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr, arith,
        unsignedSrc, tieBreakLeft, reduce_dims, /*indices=*/nullptr);
}

static LogicalResult verifyVReduceDims(VReduceOp op) {
  SmallVector<int64_t> reduceDims(op.getReduceDims());
  const auto srcVecType = cast<ShapedType>(op.getSrc().getType());
  const auto dstVecType = cast<ShapedType>(op.getDstValue().getType());

  if (reduceDims.empty()) {
    return op.emitOpError() << "have empty reduce dims array";
  }
  if (static_cast<int64_t>(reduceDims.size()) > srcVecType.getRank()) {
    return op.emitOpError() << "have too many indices in the reduce dims array";
  }

  for (int64_t idx : reduceDims) {
    if (idx < 0 || idx >= dstVecType.getRank()) {
      return op.emitOpError()
             << "have invalid index '" << idx << "' inside reduce dims array";
    }
    if (dstVecType.getDimSize(idx) != 1) {
      return op.emitOpError()
             << "invalid dst vector shape, 'DstVecDim[" << idx << "]' != 1\n";
    }
  }

  if (srcVecType.getRank() != dstVecType.getRank()) {
    return op.emitOpError() << "have src and dst with different ranks";
  }
  llvm::sort(reduceDims);
  auto constReduceDims = ArrayRef(reduceDims);
  for (auto reduceDim = constReduceDims.begin(),
            srcDim = srcVecType.getShape().begin(),
            dstDim = dstVecType.getShape().begin();
       srcDim != srcVecType.getShape().end(); ++srcDim, ++dstDim) {
    const auto idx = srcDim - srcVecType.getShape().begin();

    if (reduceDim != constReduceDims.end() && idx == *reduceDim) {
      ++reduceDim;
      continue;
    }

    if (failed(verifyCompatibleDims({*srcDim, *dstDim}))) {
      return op.emitOpError()
             << "have dim at index " << idx << " different between src and dst";
    }
  }

  return success();
}

static LogicalResult verifyVReduceArith(VReduceOp op) {
  const auto srcVecType = cast<ShapedType>(op.getSrc().getType());
  const auto dstVecType = cast<ShapedType>(op.getDstValue().getType());
  auto arith = op.getArithAttr();
  if (VReduceOp::isArgminOrArgmax(arith.getReduceOp())) {
    if (op.getDst().size() != 2)
      return op.emitOpError()
             << "with index should have exactly 2 destination operands";

    if (op.getReduceDims().size() > 1)
      return op.emitOpError()
             << "with index should have exactly 1 reduce dimension";

    if (!op.getDstIndex()) {
      return op.emitOpError() << "dst index must be defined for min_with_index "
                                 "and max_with_index";
    }
    if (failed(verifyCompatibleShape(
            cast<ShapedType>(op.getDstIndex().getType()).getShape(),
            dstVecType.getShape()))) {
      return op.emitOpError()
             << "dst index shape should be compatible with dst value";
    }
    if (!getElementTypeOrSelf(op.getDstIndex().getType()).isInteger(32)) {
      return op.emitOpError() << "invalid dst index elemtype";
    }
  } else {
    if (op.getDst().size() != 1)
      return op.emitOpError() << "should have exactly 1 destination operand";

    if (llvm::is_contained({ReduceOperation::andi, ReduceOperation::ori,
                            ReduceOperation::xori},
                           arith.getReduceOp()) &&
        !getElementTypeOrSelf(srcVecType).isInteger())
      return op.emitOpError() << "elemtype should be an integer";
  }
  return success();
}

LogicalResult VReduceOp::verify() {
  // tmpBuf can be null
  auto tmpBuf = getTempBuffer();
  if (tmpBuf && tmpBuf.getType().getShape().size() != 1) {
    return emitOpError() << "temp_buffer'rank should be one";
  }

  // fp8 check
  mlir::ModuleOp moduleOp = (*this)->getParentOfType<mlir::ModuleOp>();
  if (!hacc::utils::isAscend950(moduleOp) &&
      !hacc::utils::isAscend960(moduleOp)) {
    Type srcType = this->getSrc().getType();
    ShapedType srcVecType = cast<ShapedType>(srcType);
    Type eleType = srcVecType.getElementType();
    if (isa<Float8E4M3FNType>(eleType) || isa<Float8E5M2Type>(eleType)) {
      return this->emitError("fp8 is not supported.");
    }
  }

  if (failed(verifyVReduceDims(*this)))
    return failure();

  return verifyVReduceArith(*this);
}

Attribute VReduceOp::getInit() {
  ShapedType srcVecType = cast<ShapedType>(getSrc().getType());
  mlir::Type eleType = srcVecType.getElementType();
  mlir::hivm::ReduceOperation arith = getArithAttr().getReduceOp();

  mlir::Type f16Ty = Float16Type::get(getContext());
  mlir::Type f32Ty = Float32Type::get(getContext());
  mlir::Type i8TySL = IntegerType::get(
      getContext(), 8, IntegerType::SignednessSemantics::Signless); // signless
  mlir::Type i8TyS = IntegerType::get(
      getContext(), 8, IntegerType::SignednessSemantics::Signed); // signed
  mlir::Type i8TyU = IntegerType::get(
      getContext(), 8, IntegerType::SignednessSemantics::Unsigned); // unsigned
  mlir::Type i16TySL = IntegerType::get(
      getContext(), 16, IntegerType::SignednessSemantics::Signless); // signless
  mlir::Type i16TyS = IntegerType::get(
      getContext(), 16, IntegerType::SignednessSemantics::Signed); // signed
  mlir::Type i16TyU = IntegerType::get(
      getContext(), 16, IntegerType::SignednessSemantics::Unsigned); // unsigned
  mlir::Type i32TySL = IntegerType::get(
      getContext(), 32, IntegerType::SignednessSemantics::Signless); // signless
  mlir::Type i32TyS = IntegerType::get(
      getContext(), 32, IntegerType::SignednessSemantics::Signed); // signed
  mlir::Type i32TyU = IntegerType::get(
      getContext(), 32, IntegerType::SignednessSemantics::Unsigned); // unsigned
  mlir::Type i64TySL = IntegerType::get(
      getContext(), 64, IntegerType::SignednessSemantics::Signless); // signless
  mlir::Type i64TyS = IntegerType::get(
      getContext(), 64, IntegerType::SignednessSemantics::Signed); // signed
  mlir::Type i64TyU = IntegerType::get(
      getContext(), 64, IntegerType::SignednessSemantics::Unsigned); // unsigned

  llvm::APFloat halfZero = llvm::APFloat::getZero(llvm::APFloat::IEEEhalf());
  llvm::APFloat halfOne(llvm::APFloat::IEEEhalf(), 1);
  llvm::APFloat halfMax = llvm::APFloat::getInf(llvm::APFloat::IEEEhalf());
  llvm::APFloat halfMin =
      llvm::APFloat::getInf(llvm::APFloat::IEEEhalf(), true);

  llvm::APFloat floatZero = llvm::APFloat::getZero(llvm::APFloat::IEEEsingle());
  llvm::APFloat floatOne(llvm::APFloat::IEEEsingle(), 1);
  llvm::APFloat floatMax = llvm::APFloat::getInf(llvm::APFloat::IEEEsingle());
  llvm::APFloat floatMin =
      llvm::APFloat::getInf(llvm::APFloat::IEEEsingle(), true);

  auto toPtr = [](mlir::Type ty) { return ty.getAsOpaquePointer(); };

  // a mapping from {arithmatic operator, element type} pair to the initial
  // value
  const std::map<std::pair<mlir::hivm::ReduceOperation, const void *>,
                 std::variant<int8_t, int16_t, int32_t, int64_t, llvm::APFloat>>
      initMap = {
          {{hivm::ReduceOperation::sum, toPtr(f16Ty)}, halfZero},
          {{hivm::ReduceOperation::sum, toPtr(f32Ty)}, floatZero},
          {{hivm::ReduceOperation::sum, toPtr(i16TySL)}, (int16_t)0},
          {{hivm::ReduceOperation::sum, toPtr(i16TyS)}, (int16_t)0},
          {{hivm::ReduceOperation::sum, toPtr(i16TyU)}, (int16_t)0},
          {{hivm::ReduceOperation::sum, toPtr(i32TySL)}, 0},
          {{hivm::ReduceOperation::sum, toPtr(i32TyS)}, 0},
          {{hivm::ReduceOperation::sum, toPtr(i32TyU)}, 0},
          {{hivm::ReduceOperation::sum, toPtr(i64TySL)}, (int64_t)0},
          {{hivm::ReduceOperation::sum, toPtr(i64TyS)}, (int64_t)0},
          {{hivm::ReduceOperation::sum, toPtr(i64TyU)}, (int64_t)0},

          {{hivm::ReduceOperation::min, toPtr(f16Ty)}, halfMax},
          {{hivm::ReduceOperation::min, toPtr(f32Ty)}, floatMax},
          {{hivm::ReduceOperation::min, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::max()},

          {{hivm::ReduceOperation::max, toPtr(f16Ty)}, halfMin},
          {{hivm::ReduceOperation::max, toPtr(f32Ty)}, floatMin},
          {{hivm::ReduceOperation::max, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::min()},

          {{hivm::ReduceOperation::prod, toPtr(f16Ty)}, halfOne},
          {{hivm::ReduceOperation::prod, toPtr(f32Ty)}, floatOne},
          {{hivm::ReduceOperation::prod, toPtr(i16TySL)}, (int16_t)1},
          {{hivm::ReduceOperation::prod, toPtr(i16TyS)}, (int16_t)1},
          {{hivm::ReduceOperation::prod, toPtr(i16TyU)}, (int16_t)1},
          {{hivm::ReduceOperation::prod, toPtr(i32TySL)}, 1},
          {{hivm::ReduceOperation::prod, toPtr(i32TyS)}, 1},
          {{hivm::ReduceOperation::prod, toPtr(i32TyU)}, 1},
          {{hivm::ReduceOperation::prod, toPtr(i64TySL)}, (int64_t)1},
          {{hivm::ReduceOperation::prod, toPtr(i64TyS)}, (int64_t)1},
          {{hivm::ReduceOperation::prod, toPtr(i64TyU)}, (int64_t)1},

          {{hivm::ReduceOperation::xori, toPtr(i8TySL)}, (int8_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i8TyS)}, (int8_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i8TyU)}, (int8_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i16TySL)}, (int16_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i16TyS)}, (int16_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i16TyU)}, (int16_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i32TySL)}, 0},
          {{hivm::ReduceOperation::xori, toPtr(i32TyS)}, 0},
          {{hivm::ReduceOperation::xori, toPtr(i32TyU)}, 0},
          {{hivm::ReduceOperation::xori, toPtr(i64TySL)}, (int64_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i64TyS)}, (int64_t)0},
          {{hivm::ReduceOperation::xori, toPtr(i64TyU)}, (int64_t)0},

          {{hivm::ReduceOperation::ori, toPtr(i8TySL)}, (int8_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i8TyS)}, (int8_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i8TyU)}, (int8_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i16TySL)}, (int16_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i16TyS)}, (int16_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i16TyU)}, (int16_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i32TySL)}, 0},
          {{hivm::ReduceOperation::ori, toPtr(i32TyS)}, 0},
          {{hivm::ReduceOperation::ori, toPtr(i32TyU)}, 0},
          {{hivm::ReduceOperation::ori, toPtr(i64TySL)}, (int64_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i64TyS)}, (int64_t)0},
          {{hivm::ReduceOperation::ori, toPtr(i64TyU)}, (int64_t)0},

          {{hivm::ReduceOperation::andi, toPtr(i8TySL)}, (int8_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i8TyS)}, (int8_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i8TyU)}, (int8_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i16TySL)}, (int16_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i16TyS)}, (int16_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i16TyU)}, (int16_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i32TySL)}, -1},
          {{hivm::ReduceOperation::andi, toPtr(i32TyS)}, -1},
          {{hivm::ReduceOperation::andi, toPtr(i32TyU)}, -1},
          {{hivm::ReduceOperation::andi, toPtr(i64TySL)}, (int64_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i64TyS)}, (int64_t)-1},
          {{hivm::ReduceOperation::andi, toPtr(i64TyU)}, (int64_t)-1},

          {{hivm::ReduceOperation::min_with_index_left, toPtr(f16Ty)}, halfMax},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(f32Ty)},
           floatMax},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min_with_index_left, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::max()},

          {{hivm::ReduceOperation::min_with_index_right, toPtr(f16Ty)},
           halfMax},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(f32Ty)},
           floatMax},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::max()},
          {{hivm::ReduceOperation::min_with_index_right, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::max()},

          {{hivm::ReduceOperation::max_with_index_left, toPtr(f16Ty)}, halfMin},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(f32Ty)},
           floatMin},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max_with_index_left, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::min()},

          {{hivm::ReduceOperation::max_with_index_right, toPtr(f16Ty)},
           halfMin},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(f32Ty)},
           floatMin},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i16TySL)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i16TyS)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i16TyU)},
           std::numeric_limits<int16_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i32TySL)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i32TyS)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i32TyU)},
           std::numeric_limits<int32_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i64TySL)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i64TyS)},
           std::numeric_limits<int64_t>::min()},
          {{hivm::ReduceOperation::max_with_index_right, toPtr(i64TyU)},
           std::numeric_limits<int64_t>::min()},
      };

  Attribute ret;

  auto key = std::make_pair(arith, toPtr(eleType));
  if (initMap.find(key) != initMap.end()) {
    if (eleType.isInteger(8)) {
      ret = IntegerAttr::get(IntegerType::get(getContext(), 8),
                             std::get<int8_t>(initMap.at(key)));
    } else if (eleType.isInteger(16)) {
      ret = IntegerAttr::get(IntegerType::get(getContext(), 16),
                             std::get<int16_t>(initMap.at(key)));
    } else if (eleType.isInteger(32)) {
      ret = IntegerAttr::get(IntegerType::get(getContext(), 32),
                             std::get<int32_t>(initMap.at(key)));
    } else if (eleType.isInteger(64)) {
      ret = IntegerAttr::get(IntegerType::get(getContext(), 64),
                             std::get<int64_t>(initMap.at(key)));
    } else if (isa<Float16Type>(eleType)) {
      ret = FloatAttr::get(f16Ty, std::get<llvm::APFloat>(initMap.at(key)));
    } else if (isa<Float32Type>(eleType)) {
      ret = FloatAttr::get(f32Ty, std::get<llvm::APFloat>(initMap.at(key)));
    }
  }

  return ret;
}

bool VReduceOp::useVectorCrossIntr(bool lastAxis, int rank) {
  // only half and float datatype support VC Intrin
  auto eleType = getElementTypeOrSelf(this->getSrc().getType());
  if (!eleType.isF16() && !eleType.isF32()) {
    return false;
  }
  // For any type of sum/min/max, enable VC Intrin
  hivm::ReduceOperation arithOp = this->getArith().getReduceOp();
  if (arithOp != hivm::ReduceOperation::sum &&
      arithOp != hivm::ReduceOperation::min &&
      arithOp != hivm::ReduceOperation::max) {
    return false;
  }
  // only last-axis min max sum op with fp16 or fp32 type use vector cross
  // intrinsic
  return (lastAxis || rank == 1);
}

//===----------------------------------------------------------------------===//
// VSortOp
//===----------------------------------------------------------------------===//

static LogicalResult verifyUBSortPlacement(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (parent->hasAttr(VectorFunctionAttr::name) || util::isSIMTVF(parent))
      return op->emitOpError("must execute outside a register vector function");
  }
  return success();
}

// Memref offsets count elements. A 32-byte block holds 16 f16 or 8 f32/i32
// elements. The caller guarantees base alignment.
static bool
isUBSortBuffer(Type type, Type element, int64_t minSize,
               int64_t alignment = mlir::utils::INTR_BYTES_PER_BLOCK) {
  auto ty = dyn_cast<MemRefType>(type);
  if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() ||
      ty.getDimSize(0) < minSize || ty.getElementType() != element)
    return false;
  int64_t alignmentInElements = alignment * mlir::utils::INTR_BITS_PER_BYTE /
                                element.getIntOrFloatBitWidth();
  auto space = dyn_cast_or_null<hivm::AddressSpaceAttr>(ty.getMemorySpace());
  SmallVector<int64_t> strides;
  int64_t offset;
  return space && space.getAddressSpace() == hivm::AddressSpace::UB &&
         succeeded(utils::getStridesAndOffsetCompat(ty, strides, offset)) &&
         strides.front() == 1 && !ShapedType::isDynamic(offset) &&
         offset >= 0 && offset % alignmentInElements == 0;
}

// An eight-byte pair spans four f16 elements or two f32 elements.
static int64_t getSortPairElements(Type score) { return score.isF16() ? 4 : 2; }

static bool hasValidSortBuffers(MemRefType scores, Type indices, Type dst) {
  Type score = scores.getElementType();
  if (!score.isF16() && !score.isF32())
    return false;
  Type i32 = IntegerType::get(score.getContext(), 32);
  int64_t width = scores.getDimSize(0);
  // Compare capacity in pairs to avoid overflow for large vbs32 inputs.
  return isUBSortBuffer(scores, score, width) &&
         isUBSortBuffer(indices, i32, width) &&
         isUBSortBuffer(dst, score, /*minSize=*/0) &&
         cast<MemRefType>(dst).getDimSize(0) / getSortPairElements(score) >=
             width;
}

// Compare contiguous buffers in bytes because their element types can differ.
// Only reject overlap when both views can be traced to the same storage.
static LogicalResult verifyDisjointUBSortBuffers(Operation *op) {
  struct Range {
    Value base;
    llvm::APInt begin, end;
  };
  SmallVector<Range, 4> ranges;
  for (Value buffer : op->getOperands()) {
    auto type = cast<MemRefType>(buffer.getType());
    // Widen before scaling i64 offsets and adding the buffer size.
    auto bytes = [&](int64_t elements) {
      return llvm::APInt(128, elements) *
             (type.getElementTypeBitWidth() / mlir::utils::INTR_BITS_PER_BYTE);
    };
    auto begin = bytes(utils::getStridesAndOffsetCompat(type).second);
    // The final layout includes subview offsets. A memref.view additionally
    // shifts the aligned pointer by a byte count.
    while (Operation *def = buffer.getDefiningOp()) {
      if (auto view = dyn_cast<memref::ViewOp>(def)) {
        auto shift = getConstantIntValue(view.getByteShift());
        if (!shift || *shift < 0)
          break;
        begin += *shift;
      } else if (!isa<memref::SubViewOp, memref::CastOp,
                      memref::ReinterpretCastOp, memref::ExpandShapeOp,
                      memref::CollapseShapeOp>(def)) {
        break;
      }
      buffer = def->getOperand(0);
    }

    auto end = begin + bytes(type.getDimSize(0));
    for (auto [i, other] : llvm::enumerate(ranges)) {
      if (buffer == other.base && begin.ult(other.end) && other.begin.ult(end))
        return op->emitOpError(
                   "requires non-overlapping UB buffers for operands #")
               << i << " and #" << ranges.size();
    }
    ranges.push_back({buffer, std::move(begin), std::move(end)});
  }
  return success();
}

LogicalResult VBS32Op::verify() {
  if (failed(verifyUBSortPlacement(getOperation())))
    return failure();
  auto scores = cast<MemRefType>(getScores().getType());
  if (scores.getRank() != 1 || !scores.hasStaticShape())
    return emitOpError("requires static rank-1 sort buffers");
  int64_t width = scores.getDimSize(0);
  // block_sort batches at most 255 repeats per instruction.
  if (width <= 0 || width % VBITSORT_NUM_PER_REPEAT)
    return emitOpError(
        "requires score count divisible by 32 and greater than zero");
  if (!hasValidSortBuffers(scores, getIndices().getType(), getDst().getType()))
    return emitOpError(
        "requires contiguous UB f16 or f32 scores, i32 indices "
        "and matching pair output with static 32-byte-aligned offsets");
  return verifyDisjointUBSortBuffers(getOperation());
}

LogicalResult MergeSortOp::verify() {
  if (failed(verifyUBSortPlacement(getOperation())))
    return failure();
  auto src = cast<MemRefType>(getSrc().getType());
  if (src.getRank() != 1 || !src.hasStaticShape())
    return emitOpError("requires static rank-1 merge buffers");
  Type storage = src.getElementType();
  if (!storage.isF16() && !storage.isF32())
    return emitOpError("requires f16 or f32 pair storage");
  int64_t size = src.getDimSize(0);
  int64_t slots = getSortPairElements(storage);
  int64_t pairs = size / slots;
  int64_t run = getRunSize();
  // vmrgsort4 limits each input list to 4095 pairs. The input must
  // contain at least two complete runs, independent of the VBS32 block size.
  if (size % slots || run < 1 || run > 4095 || pairs < 2 * run || pairs % run)
    return emitOpError("invalid merge size or run_size");
  // Repeat mode requires complete groups of four equal-length runs.
  int64_t runs = pairs / run;
  if (runs != 2 && runs != 3 && runs % 4 != 0)
    return emitOpError("requires two or three runs or a multiple of four runs");
  // The input may start at any eight-byte pair boundary. The output
  // still requires a full 32-byte UB block boundary.
  if (!isUBSortBuffer(src, storage, size, /*alignment=*/8) ||
      !isUBSortBuffer(getDst().getType(), storage, size))
    return emitOpError("requires matching contiguous UB pair buffers with "
                       "8-byte input and 32-byte output alignment and "
                       "sufficient output capacity");
  return verifyDisjointUBSortBuffers(getOperation());
}

LogicalResult VSortPairsOp::verify() {
  if (failed(verifyUBSortPlacement(getOperation())))
    return failure();
  auto scores = cast<MemRefType>(getScores().getType());
  if (scores.getRank() != 1 || !scores.hasStaticShape())
    return emitOpError("requires statically sized one-dimensional scores");
  int64_t width = scores.getDimSize(0);
  // The four-way merge tree grows from 32 to 128, 512 and 2048 pairs
  // per run. Merging four 2048-pair runs produces 8192 pairs. A further
  // stage would exceed the 4095-pair limit of an input list.
  if (width <= 0 || width > 8192 || width % VBITSORT_NUM_PER_REPEAT)
    return emitOpError("requires a multiple of 32 scores in [32, 8192]");

  // Scratch stores two i32 words per pair for both precisions.
  auto i32 = IntegerType::get(getContext(), 32);
  if (!hasValidSortBuffers(scores, getIndices().getType(),
                           getDst().getType()) ||
      !isUBSortBuffer(getScratch().getType(), i32, 2 * width))
    return emitOpError(
        "requires aligned contiguous UB f16 or f32 scores, i32 indices, "
        "matching pair output and i32 scratch with nonnegative static offsets");
  return verifyDisjointUBSortBuffers(getOperation());
}

void VSortOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                    TypeRange result, Value src, ValueRange dst,
                    bool descending, int64_t sort_axis) {
  build(odsBuilder, odsState, result, src, dst,
        /*temp_buffer=*/nullptr, descending, sort_axis);
}

Value VSortOp::getDstValue() { return getDst()[0]; }

Value VSortOp::getDstIndex() {
  assert(getDst().size() == 2 && "there should be 2 operands");
  return getDst()[1];
}

int64_t VSortOp::getSignedSortAxis() {
  return getSortAxisAttr().getValue().getSExtValue();
}

LogicalResult VSortOp::verify() {
  // tmpBuf can be null
  auto tmpBuf = getTempBuffer();
  if (tmpBuf && tmpBuf.getType().getShape().size() != 1) {
    return emitOpError() << "temp_buffer'rank should be one";
  }

  int64_t sortAxis = this->getSignedSortAxis();
  ShapedType srcVecType = cast<ShapedType>(getSrc().getType());
  if (sortAxis != srcVecType.getRank() - 1 && sortAxis != -1) {
    return emitOpError() << "Currently only tail axis sorting is supported";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VTransposeOp
//===----------------------------------------------------------------------===//

bool VTransposeOp::isLastDimTranspose() {
  // Both the membased and the regbase pipeline run `hivm-flatten-ops` after the
  // align passes, so the align passes have to reason about the shape this op is
  // lowered with rather than about its raw shape. Ask the flatten interface
  // what the op looks like once unit dims are folded away.
  //
  // This catches a genuine last-axis transpose hidden behind unit dims, e.g.
  // `13x1x4x1` with `permutation = [2, 1, 0, 3]` flattening to a `13x4 -> 4x13`
  // transpose. Comparing against the raw last dim answers "no" and leaves the
  // flattened transpose on a `transpose_*_with_last_axis` template whose
  // operands are rounded up to whole blocks -> out-of-bounds accesses.
  //
  // The flatten analysis reads memref layouts, so it only applies to
  // buffer-form ops. Tensor-form ops - which the verifier reaches through
  // `isLastTwoAxesTranspose` - and buffer-form ops whose flattening fails use
  // the raw-shape check below.
  if (hasPureBufferSemantics()) {
    if (auto flattenOp = dyn_cast<FlattenInterface>(getOperation())) {
      auto flattenResult = flattenOp.getFlattened(FlattenOptions());
      if (succeeded(flattenResult)) {
        int64_t flatRank = flattenResult->getRankAfterFlatten();
        ArrayRef<int64_t> adjustedDims = flattenResult->adjustedTargetDims;
        // The two flatten implementations encode `adjustedTargetDims`
        // differently; `VTransposeOp::adjustTargetDimensions` branches the same
        // way.
        auto moduleOp = getOperation()->getParentOfType<ModuleOp>();
        bool isRegBased = hacc::utils::hasTargetAttr(moduleOp) &&
                          hacc::utils::isRegBasedArch(moduleOp);
        if (flatRank > 0) {
          int64_t lastFlatDim = flatRank - 1;
          if (!isRegBased) {
            // A2/A3 (uniform-reassociation flatten): just the two swapped
            // axes, so the last dim is transposed iff it is one of them.
            return llvm::is_contained(adjustedDims, lastFlatDim);
          }
          // RegBase (A5): the full flattened permutation, so the last dim is
          // transposed iff the permutation moves it. Unlike the membership
          // test above, this indexed read needs a bounds precondition.
          if (static_cast<int64_t>(adjustedDims.size()) == flatRank) {
            return adjustedDims[lastFlatDim] != lastFlatDim;
          }
        }
      }
    }
  }

  SmallVector<int64_t> transposeLoopDims;
  getTransposeLoopDims(transposeLoopDims);
  auto dimSize = getNumLoops();
  if (std::find(transposeLoopDims.begin(), transposeLoopDims.end(),
                dimSize - 1) == transposeLoopDims.end()) {
    return false;
  }

  return true;
}

bool VTransposeOp::isLastTwoAxesTranspose() {
  if (!isLastDimTranspose()) {
    return false;
  }

  SmallVector<int64_t> transposeLoopDims;
  getTransposeLoopDims(transposeLoopDims);
  return transposeLoopDims[0] == (transposeLoopDims[1] - 1);
}

LogicalResult VTransposeOp::verify() {
  ArrayRef<int64_t> permutation = this->getPermutation();
  size_t permSize = permutation.size();
  Type srcElemType = getElementTypeOrSelf(getSrc().getType());

  auto moduleOp =
      this->getOperation()->template getParentOfType<mlir::ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !(hacc::utils::isAscend910_95(moduleOp) ||
        hacc::utils::isRegBasedArch(moduleOp)) &&
      (llvm::isa<mlir::Float8E4M3FNType>(srcElemType) ||
       llvm::isa<mlir::Float8E5M2Type>(srcElemType)))
    return emitOpError("Current hardware doesn't support fp8 type");
  if (permutation.empty()) {
    return emitOpError() << "Permutation array should not be empty.";
  }

  ShapedType srcVecType = cast<ShapedType>(getSrc().getType());
  if (static_cast<int64_t>(permSize) != srcVecType.getRank()) {
    return emitOpError() << "Permutation size should be equal to src rank";
  }

  int tranposeAxisNum = 0;
  for (int64_t idx : permutation) {
    if (idx < 0 || idx >= srcVecType.getRank()) {
      return emitOpError() << "have invalid index '" << idx
                           << "' inside permutation array";
    }
    if (idx != permutation[idx]) {
      tranposeAxisNum++;
    }
  }
  const int supportedTransposeAxisNum = 2;
  if (tranposeAxisNum != supportedTransposeAxisNum) {
    int rank = srcVecType.getRank();
    int swaps = 0;
    int supportedSwapNum = 2;
    if (rank == 4) {
      llvm::SmallVector<bool, 8> vis(permSize, false);
      for (size_t i = 0; i < permSize; ++i) {
        if (vis[i])
          continue;
        size_t j = i, len = 0;
        while (!vis[j]) {
          vis[j] = 1;
          j = (size_t)permutation[j];
          ++len;
        }
        swaps += (int)len - 1;
      }
    }
    if (rank == 4 && swaps != supportedSwapNum) {
      return emitOpError()
             << "Vtranspose supports only swapping two axes; for rank-4, "
                "also allows permutations equivalent to two swaps (got moved="
             << tranposeAxisNum << ", swaps=" << swaps << ")";
    }
  }

  // Verify elem type and rank of src/dst/res
  ShapedType dstVecType = cast<ShapedType>(getDst().getType());
  if (srcVecType.getElementType() != dstVecType.getElementType()) {
    return emitOpError() << "ElementType of src and dst are not the same";
  }

  if (srcVecType.getRank() != dstVecType.getRank()) {
    return emitOpError() << "Rank of src and dst are not the same";
  }

  if (hasPureTensorSemantics()) {
    auto res = getResult()[0];
    auto resShapedType = cast<ShapedType>(res.getType());
    if (resShapedType.getElementType() != srcVecType.getElementType()) {
      return emitOpError() << "ElementType of src and res are not the same";
    }
    if (resShapedType.getRank() != srcVecType.getRank()) {
      return emitOpError() << "Rank of src and res are not the same";
    }
  }

  if (getDisableAlign()) {
    if (!isLastTwoAxesTranspose()) {
      return emitOpError()
             << "Disabled allign mode supports only last 2 axes transpose";
    }

    if (hasPureBufferSemantics()) {
      auto srcMemRefType = cast<MemRefType>(getSrc().getType());
      auto dstMemRefType = cast<MemRefType>(getDst().getType());
      auto srcMemSpaceAttr = srcMemRefType.getMemorySpace();
      auto dstMemSpaceAttr = dstMemRefType.getMemorySpace();
      if (srcMemSpaceAttr && dstMemSpaceAttr) {
        std::vector<std::unique_ptr<util::OperAlignInfo>> alignList;
        if (getUnAlignSizeInfo(*this, &alignList).failed()) {
          return failure();
        }

        auto srcShape = srcMemRefType.getShape();

        auto elemTypeBytes = srcMemRefType.getElementTypeBitWidth() /
                             mlir::utils::INTR_BITS_PER_BYTE;

        SmallVector<int64_t> transposeLoopDims;
        getTransposeLoopDims(transposeLoopDims);

        auto firstAlign =
            alignList[1]->alignBytes[0] / static_cast<int>(elemTypeBytes);
        auto firstDim = srcShape[transposeLoopDims[0]];

        auto lastAlign =
            alignList[0]->alignBytes[0] / static_cast<int>(elemTypeBytes);
        auto lastDim = srcShape[transposeLoopDims[1]];

        if ((firstDim % firstAlign == 0) && (lastDim % lastAlign == 0)) {
          return emitOpError("VTransposeOp supports unaligned mode only for "
                             "tensors with second unaligned dim");
        }

        if (firstDim % (firstAlign * lastAlign)) {
          return emitOpError("VTransposeOp supports unaligned mode only for "
                             "tensors with double-aligned first axis");
        }
      }
    }
  }

  return success();
}

void VTransposeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                         TypeRange result, Value src, Value dst,
                         DenseI64ArrayAttr permutation, bool disable_align) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        permutation, disable_align);
}

//===----------------------------------------------------------------------===//
// VArangeOp
//===----------------------------------------------------------------------===//

void VArangeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value dst) {
  SmallVector<Value, 3> strides;
  Value offset = Value();
  VArangeOp::getOffsetFromValue(odsBuilder, odsState.location, offset);
  VArangeOp::getStridesFromValue(odsBuilder, odsState.location, dst, strides);
  build(odsBuilder, odsState, result, dst, offset, strides);
}

void VArangeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value dst, Value offset) {
  SmallVector<Value, 3> strides;
  VArangeOp::getOffsetFromValue(odsBuilder, odsState.location, offset);
  VArangeOp::getStridesFromValue(odsBuilder, odsState.location, dst, strides);
  build(odsBuilder, odsState, result, dst, offset, strides);
}

LogicalResult VArangeOp::verify() {
  // stride should not be empty
  if (this->getStrides().empty())
    return emitOpError() << "stride array should not be empty";

  // number of stide should match the ranke of the dst
  ShapedType dstVecType = cast<ShapedType>(getDst().getType());
  if (dstVecType.getRank() != static_cast<int64_t>(this->getStrides().size()))
    return emitOpError() << "stride array size should match the rank of dst";

  return success();
}

void VArangeOp::getOffsetFromValue(OpBuilder &builder, Location loc,
                                   Value &offset) {
  offset = offset == nullptr
               ? builder.createOrFold<arith::ConstantIndexOp>(loc, 0)
               : offset;
}

void VArangeOp::getStridesFromValue(OpBuilder &builder, Location loc, Value val,
                                    SmallVectorImpl<Value> &strides) {
  auto shapedTy = cast<ShapedType>(val.getType());
  Value constOne = builder.createOrFold<arith::ConstantIndexOp>(loc, 1);
  int rank = shapedTy.getRank();
  // Number of strides equal to number of ranks, fill with one's
  strides.append(rank, constOne);
  // Reverse iterater to fill rank from back to forward
  for (int dim = rank - 1; dim > 0; --dim) {
    Value size;
    if (isa<MemRefType>(shapedTy))
      size = builder.createOrFold<memref::DimOp>(loc, val, dim);
    else if (isa<TensorType>(shapedTy))
      size = builder.createOrFold<tensor::DimOp>(loc, val, dim);
    else
      llvm::report_fatal_error(
          "Expected arange to be initialized with tensor or memref type.");
    strides[dim - 1] =
        builder.createOrFold<arith::MulIOp>(loc, strides[dim], size);
  }
}

//===----------------------------------------------------------------------===//
// VInterleaveOp
//===----------------------------------------------------------------------===//

void VInterleaveOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                          TypeRange result, ValueRange src, Value dst) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr);
}

void VInterleaveOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                          TypeRange result, ValueRange src, Value dst,
                          int64_t interleave_channel_nums) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        interleave_channel_nums);
}

LogicalResult VInterleaveOp::verify() {
  auto inputs = getSrc();
  const int supportedTensorSize = 2;
  if (inputs.size() != supportedTensorSize ||
      inputs.size() != getInterleaveChannelNums()) {
    return emitOpError() << "Only support interleave two tensor2";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// VDeinterleaveOp
//===----------------------------------------------------------------------===//

LogicalResult VDeinterleaveOp::verify() {
  auto outputs = getDst();
  auto mode = getIndexMode();
  if (mode == hivm::DeinterleaveMode::ALL_CHANNELS) {
    if (outputs.size() != static_cast<size_t>(getDeInterLeaveChannelNum())) {
      return emitOpError() << "output num mismatch with channel num";
    }
  } else {
    if (outputs.size() != 1) {
      return emitOpError()
             << "output num for CHANNEL_0 CHANNEL_1 should be one";
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// VXor
//===----------------------------------------------------------------------===//

void VXorOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        transpose, broadcast);
}

//===----------------------------------------------------------------------===//
// VMulExtendedOp
//===----------------------------------------------------------------------===//

void VMulextendedOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                           TypeRange result, ValueRange src, ValueRange dst) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr);
}

//===----------------------------------------------------------------------===//
// VPowOp
//===----------------------------------------------------------------------===//

void VPowOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr);
}

//===----------------------------------------------------------------------===//
// VPadOp
//===----------------------------------------------------------------------===//

// Return a vector of all the static or dynamic values (low/high padding) of
// the op.
SmallVector<OpFoldResult> VPadOp::getMixedPadImpl(ArrayRef<int64_t> staticAttrs,
                                                  ValueRange values) {
  Builder builder(*this);
  SmallVector<OpFoldResult> res;
  unsigned numDynamic = 0;
  unsigned count = staticAttrs.size();
  for (unsigned idx = 0; idx < count; ++idx) {
    if (ShapedType::isDynamic(staticAttrs[idx]))
      res.push_back(values[numDynamic++]);
    else
      res.push_back(builder.getI64IntegerAttr(staticAttrs[idx]));
  }
  return res;
}

SmallVector<OpFoldResult> VPadOp::getMixedLowPad() {
  return getMixedPadImpl(getStaticLow(), getLow());
}

SmallVector<OpFoldResult> VPadOp::getMixedHighPad() {
  return getMixedPadImpl(getStaticHigh(), getHigh());
}

//===----------------------------------------------------------------------===//
// VGatherOp
//===----------------------------------------------------------------------===//

void VGatherOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value indices, Value dst) {
  build(odsBuilder, odsState, result, src, indices, dst,
        /*temp_buffer=*/nullptr, /*gather_axis=*/IntegerAttr());
}

void VGatherOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value indices, Value dst,
                      int64_t axis) {
  build(odsBuilder, odsState, result, src, indices, dst,
        /*temp_buffer=*/nullptr, odsBuilder.getI64IntegerAttr(axis));
}

//===----------------------------------------------------------------------===//
// VCumprodOp
//===----------------------------------------------------------------------===//

LogicalResult VCumprodOp::verify() { return verifyCumOp(*this); }

void VCumprodOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                       TypeRange result, Value src, Value dst,
                       DenseI64ArrayAttr cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        /*temp_buffer=*/nullptr, cumDims,
        BoolAttr::get(odsBuilder.getContext(), reverse));
}

void VCumprodOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                       TypeRange result, Value src, Value dst,
                       ArrayRef<int64_t> cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        DenseI64ArrayAttr::get(odsBuilder.getContext(), cumDims), reverse);
}

//===----------------------------------------------------------------------===//
// VCumsumOp
//===----------------------------------------------------------------------===//

LogicalResult VCumsumOp::verify() { return verifyCumOp(*this); }

void VCumsumOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      DenseI64ArrayAttr cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        /*temp_buffer=*/nullptr, cumDims,
        BoolAttr::get(odsBuilder.getContext(), reverse));
}

void VCumsumOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      ArrayRef<int64_t> cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        DenseI64ArrayAttr::get(odsBuilder.getContext(), cumDims), reverse);
}

//===----------------------------------------------------------------------===//
// VCummaxOp
//===----------------------------------------------------------------------===//

LogicalResult VCummaxOp::verify() { return verifyCumOp(*this); }

void VCummaxOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      DenseI64ArrayAttr cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        /*temp_buffer=*/nullptr, cumDims,
        BoolAttr::get(odsBuilder.getContext(), reverse),
        /*propagate_nan=*/BoolAttr::get(odsBuilder.getContext(), true));
}

void VCummaxOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      ArrayRef<int64_t> cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        DenseI64ArrayAttr::get(odsBuilder.getContext(), cumDims), reverse);
}

//===----------------------------------------------------------------------===//
// VCumminOp
//===----------------------------------------------------------------------===//

LogicalResult VCumminOp::verify() { return verifyCumOp(*this); }

void VCumminOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      DenseI64ArrayAttr cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        /*temp_buffer=*/nullptr, cumDims,
        BoolAttr::get(odsBuilder.getContext(), reverse),
        /*propagate_nan=*/BoolAttr::get(odsBuilder.getContext(), true));
}

void VCumminOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                      TypeRange result, Value src, Value dst,
                      ArrayRef<int64_t> cumDims, bool reverse) {
  build(odsBuilder, odsState, result, src, dst,
        DenseI64ArrayAttr::get(odsBuilder.getContext(), cumDims), reverse);
}

//===----------------------------------------------------------------------===//
// VCmpOp
//===----------------------------------------------------------------------===//

void VCmpOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   hivm::CompareMode compare_mode) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        /*is_signed=*/true, compare_mode,
        /*transpose=*/{}, /*broadcast=*/{});
}

void VCmpOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   hivm::CompareModeAttr compare_mode) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        /*is_signed=*/odsBuilder.getBoolAttr(true), compare_mode,
        /*transpose=*/odsBuilder.getDenseI64ArrayAttr({}),
        /*broadcast=*/odsBuilder.getDenseI64ArrayAttr({}));
}

void VCmpOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   hivm::CompareModeAttr compare_mode,
                   DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/nullptr,
        /*is_signed=*/odsBuilder.getBoolAttr(true), compare_mode, transpose,
        broadcast);
}

void VCmpOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                   TypeRange result, ValueRange src, ValueRange dst,
                   bool is_signed, hivm::CompareMode compare_mode,
                   DenseI64ArrayAttr transpose, DenseI64ArrayAttr broadcast) {
  if (!transpose)
    transpose = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});
  if (!broadcast)
    broadcast = DenseI64ArrayAttr::get(odsBuilder.getContext(), {});

  build(odsBuilder, odsState, result, src, dst, /*temp_buffer=*/Value(),
        is_signed, compare_mode, transpose, broadcast);
}
