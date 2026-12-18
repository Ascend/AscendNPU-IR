//===- AVEVFOps.cpp - AVE Regbased ops implementation -------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include <numeric>
#include <string>

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
using namespace mlir::hivmave;

//===----------------------------------------------------------------------===//
// AVE Regbase Op
//===----------------------------------------------------------------------===//

static bool IsAllowedAVEBitsVector(Type type) {
  if (auto vecType = ::mlir::dyn_cast<VectorType>(type)) {
    int factor = vecType.getElementType().isInteger(64) ? 2 : 1;
    return vecType.getRank() <= 1 &&
           vecType.getNumElements() *
                   static_cast<int64_t>(vecType.getElementType().getIntOrFloatBitWidth()) <=
               factor * mlir::hivm::util::VL_BITS;
  }
  return false;
}

static Type getElementType(Type type) {
  auto vecType = ::mlir::dyn_cast<VectorType>(type);
  if (vecType)
    return vecType.getElementType();
  return nullptr;
}

template <typename HIVMAVEOp> hivm::TypeFn getTypeDeductionHint(HIVMAVEOp op) {
  if constexpr (std::is_same_v<HIVMAVEOp, VFVMULLOp>)
    return op.getCast();

  if constexpr (std::is_same_v<HIVMAVEOp, VMaxUIOp> ||
                std::is_same_v<HIVMAVEOp, VMinUIOp> ||
                std::is_same_v<HIVMAVEOp, VMaxsUIOp> ||
                std::is_same_v<HIVMAVEOp, VMinsUIOp>) {
    return hivm::TypeFn::cast_unsigned;
  }

  return hivm::TypeFn::cast_signed;
}

#define GET_OP_CLASSES
#include "bishengir/Dialect/HIVMAVE/IR/AVEOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Macros to help generate Interface Method `getOpLibraryCallName`
//===----------------------------------------------------------------------===//

#define ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION(OP_NAME)                     \
  std::string OP_NAME::getOpLibraryCallName() {                                \
    std::string baseCallName = getOpName().str();                              \
    auto elemType = getElementTypeOrSelf(getOperands()[0].getType());          \
    std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);  \
    std::string libName = baseCallName + "_" + elemTypeName;                   \
    std::replace(libName.begin(), libName.end(), '.', '_');                    \
    return libName;                                                            \
  }

#define ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_IRREGULAR(OP_NAME)           \
  std::string OP_NAME::getOpLibraryCallName() {                                \
    std::string baseCallName = getOpName().str();                              \
    auto elemType = getElementTypeOrSelf(getRes().getType());                  \
    std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);  \
    std ::string libName =                                                     \
        "_mlir_ciface_" + baseCallName + "_" + elemTypeName;                   \
    std::replace(libName.begin(), libName.end(), '.', '_');                    \
    return libName;                                                            \
  }

#define ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(OP_NAME)          \
  std::string OP_NAME::getOpLibraryCallName() {                                \
    std::string baseCallName = getIntrinsicName().str();                       \
    auto elemType = getElementTypeOrSelf(getOperands()[0].getType());          \
    auto typeDeductionHint = getTypeDeductionHint(*this);                      \
    std::string elemTypeName =                                                 \
        hivm::util::getTypeName(getLoc(), elemType, typeDeductionHint);        \
    std::string libName = "_mlir_ciface_" + baseCallName + "_" + elemTypeName; \
    std::replace(libName.begin(), libName.end(), '.', '_');                    \
    return libName;                                                            \
  }

#define ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(OP_NAME)                   \
  std::string OP_NAME::getOpLibraryCallName() {                                \
    std::string baseCallName = "cast";                                         \
    auto elemType0 = getElementTypeOrSelf(getOperands()[0].getType());         \
    auto elemType1 = getElementTypeOrSelf(getResult().getType());              \
    std::string elemTypeName0 =                                                \
        hivm::util::getTypeName(getLoc(), elemType0);                        \
    std::string elemTypeName1 =                                                \
        hivm::util::getTypeName(getLoc(), elemType1);                        \
    std::string libName = "_mlir_ciface_" + baseCallName + "_" +               \
                          elemTypeName0 + "_to_" + elemTypeName1;              \
    if (std::string(#OP_NAME) == "VFUIntToFpOp" or                             \
        std::string(#OP_NAME) == "VFExtUIOp")                                  \
      libName = "_mlir_ciface_" + baseCallName + "_" + "u" +                   \
                elemTypeName0 + "_to_" + elemTypeName1;                        \
    else if (std::string(#OP_NAME) == "VFFpToUIntOp")                          \
      libName = "_mlir_ciface_" + baseCallName + "_" +                         \
                elemTypeName0 + "_to_" + "u" + elemTypeName1;                  \
    std::replace(libName.begin(), libName.end(), '.', '_');                    \
    return libName;                                                            \
  }

// VCmp(s) use attribute to construct library function name
#define ENABLE_CMP_OP_LIBRARY_CALL_CONVENTION(OP_NAME)                         \
  std::string OP_NAME::getOpLibraryCallName() {                                \
    std::string baseCallName = getOpName().str();                              \
    auto cmpKind = getCmp();                                                   \
    std::string cmpStrRaw = stringifyCmpType(cmpKind).str();                   \
    std::transform(cmpStrRaw.begin(), cmpStrRaw.end(), cmpStrRaw.begin(),      \
                   [](unsigned char c) { return std::tolower(c); });           \
    std::array<std::string, 4> uops = {"ult", "ugt", "ule", "uge"};            \
    const bool isUnsignedOp =                                                  \
        std::find(uops.begin(), uops.end(), cmpStrRaw) != uops.end();          \
    hivm::TypeFn typeDeductionHint = isUnsignedOp                              \
                                         ? hivm::TypeFn::cast_unsigned         \
                                         : hivm::TypeFn::cast_signed;          \
    auto elemType = getElementTypeOrSelf(getOperands()[0].getType());          \
    std::string elemTypeName =                                                 \
        hivm::util::getTypeName(getLoc(), elemType, typeDeductionHint);      \
    std::string libName =                                                      \
        "_mlir_ciface_" + baseCallName + "_" + cmpStrRaw + "_" + elemTypeName; \
    std::replace(libName.begin(), libName.end(), '.', '_');                    \
    return libName;                                                            \
  }

std::string VFTruncIOp::getOpLibraryCallName() {
  std::string baseCallName = "cast";
  auto elemType0 = getElementTypeOrSelf(getOperands()[0].getType());
  auto elemType1 = getElementTypeOrSelf(getResult().getType());
  std::string elemTypeName0 =
      hivm::util::getTypeName(getLoc(), elemType0);
  std::string elemTypeName1 =
      hivm::util::getTypeName(getLoc(), elemType1);
  std::string libName = "_mlir_ciface_" + baseCallName + "_" +
                        elemTypeName0 + "_to_" + elemTypeName1;
  if (getSat()) {
    if (auto uniAttr = getUni()) {
      auto uni = *uniAttr;
      if (uni == hivm::UnsignedMode::SI2UI) {
        libName = "_mlir_ciface_" + baseCallName + "_" +
                  elemTypeName0 + "_to_" + "u" + elemTypeName1 + "_sat";
      } else if (uni == hivm::UnsignedMode::UI2SI) {
        libName = "_mlir_ciface_" + baseCallName + "_" + "u" +
                elemTypeName0 + "_to_" + elemTypeName1 + "_sat";
      } else if (uni == hivm::UnsignedMode::UI2UI) {
        libName = "_mlir_ciface_" + baseCallName + "_" + "u" +
                elemTypeName0 + "_to_" + "u" + elemTypeName1 + "_sat";
      } else if (uni == hivm::UnsignedMode::SI2SI) {
        libName = "_mlir_ciface_" + baseCallName + "_" +
                elemTypeName0 + "_to_" + elemTypeName1 + "_sat";
      }
    }
  }
  std::replace(libName.begin(), libName.end(), '.', '_');
  return libName;
}

std::string VFLoadOp::getOpLibraryCallName() {
  std::string baseCallName = getOpName().str();
  LoadDist pattern = getPattern();
  std::string patternStr = stringifyLoadDist(pattern).str();
  Type elemType = getElementTypeOrSelf(getResult(0).getType());
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  mlir::OperandRange indices = getIndices();
  unsigned rank = indices.size();
  std::string libName = baseCallName + "_" + patternStr + "_" + elemTypeName;
  if (pattern != LoadDist::BRC_B64 && (*this)->hasAttr("ave.unaligned_ub_access")) {
    libName += "_unalign_rank" + std::to_string(rank);
  } else {
    libName += "_rank" + std::to_string(rank);
  }
  std::replace(libName.begin(), libName.end(), '.', '_');
  return libName;
}

std::string VFMaskedStoreOp::getOpLibraryCallName() {
  std::string baseCallName = getOpName().str();
  StoreDist pattern = getPattern();
  std::string patternStr = stringifyStoreDist(pattern).str();
  Type elemType = getElementTypeOrSelf(getOperands()[0].getType());
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  mlir::OperandRange indices = getIndices();
  unsigned rank = indices.size();
  std::string libName = baseCallName + "_" + patternStr + "_" + elemTypeName;
  if (pattern != StoreDist::ONEPT_B64 && (*this)->hasAttr("ave.unaligned_ub_access")) {
    libName += "_unalign_rank" + std::to_string(rank);
  } else {
    libName += "_rank" + std::to_string(rank);
  }
  std::replace(libName.begin(), libName.end(), '.', '_');
  return libName;
}

std::string VFGatherOp::getOpLibraryCallName() {
  std::string baseCallName = getOpName().str();
  auto resVecTy = mlir::cast<VectorType>(getRes().getType());
  Type elemType = resVecTy.getElementType();
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  mlir::OperandRange indices = getIndices();
  unsigned rank = indices.size();
  std::string libName = baseCallName + "_" + elemTypeName + "_rank" + std::to_string(rank);
  std::replace(libName.begin(), libName.end(), '.', '_');
  return libName;
}

static std::string stringifyCombineKind(CombiningKind kind) {
  switch (kind) {
  case CombiningKind::ADD:
    return "vcadd";
  case CombiningKind::MAX:
  case CombiningKind::UMAX:
    return "vcmax";
  case CombiningKind::MIN:
  case CombiningKind::UMIN:
    return "vcmin";
  default:
    std::string message = "Unhandled CombiningKind::" + mlir::hivmave::stringifyCombiningKind(kind).upper() + " in switch";
    llvm::report_fatal_error(llvm::StringRef(message));
  }
}

// FIXME: CombiningKind::XORI is unsupported by current CCEC version, remove assert and add support in stringifyCombineKind when so
// Hint: execute 'find ~ -type f -name __clang_cce_vector_intrinsics.h'
std::string ReductionOp::getOpLibraryCallName() {
  CombiningKind kind = getKind();
  assert(kind != CombiningKind::XORI);
  std::string baseCallName = stringifyCombineKind(kind);
  auto elemType = getElementTypeOrSelf(getOperands()[0].getType());
  hivm::TypeFn casting = isUnsigned() ? hivm::TypeFn::cast_unsigned
                                      : hivm::TypeFn::cast_signed;
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType, casting);
  std::string libName = "_mlir_ciface_" + baseCallName + "_" + elemTypeName;
  return libName;
}

std::string VFDivOp::getOpLibraryCallName() {
  std::string baseCallName = getOpName().str();
  std::replace(baseCallName.begin(), baseCallName.end(), '.', '_');
  auto elemType = getElementTypeOrSelf(getOperands()[0].getType());
  auto casting = getCast();
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType, casting);
  std::string libName = "_mlir_ciface_" + baseCallName + "_" + elemTypeName;
  return libName;
}

// Ops have MemrefType as input
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION(VFScatterOp)

// default VectorType Only Ops -- Unary
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFAbsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFNegOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFNotOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFSqrtFHPOp)

// default VectorType Only Ops -- Binary
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFAddOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMulOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFSubOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMaxOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMinOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMaxSIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMaxUIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMinSIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMinUIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFAndOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFOrOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFXorOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFDivFHPOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFModOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFModUIOp)

// default VectorType Only Ops -- vector-scalar
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFAddsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMulsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMaxsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFMinsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMinsSIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMaxsSIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMinsUIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VMaxsUIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFLRelusOp)

// default VectorType Only Ops -- others
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFShlOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFShrOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFShlsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFShrsOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFInterleaveOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFDeInterleaveOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFVMULLOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_NON_MEMREF(VFSlideOp)

// cast-like Ops
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFExtSIOp)
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFExtUIOp)
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFFpToSIntOp)
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFFpToUIntOp)
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFSIntToFpOp)
ENABLE_CAST_LIKE_OP_LIBRARY_CALL_CONVENTION(VFUIntToFpOp)

// Cmp Ops
ENABLE_CMP_OP_LIBRARY_CALL_CONVENTION(VFCmpOp)
ENABLE_CMP_OP_LIBRARY_CALL_CONVENTION(VFCmpS)

// default lib name for irregular Ops
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_IRREGULAR(VFVCIOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_IRREGULAR(VFSelectOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_IRREGULAR(VFVpackOp)
ENABLE_DEFAULT_OP_LIBRARY_CALL_CONVENTION_IRREGULAR(VFVunpackOp)

// to align with template function call name
std ::string VFBroadcastScalarOp ::getOpLibraryCallName() {
  auto elemType = getElementTypeOrSelf(getSrc().getType());
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  return "_mlir_ciface_vbr_" + elemTypeName;
}

std ::string VFBroadcastScalarMaskOp ::getOpLibraryCallName() {
  auto elemType = getElementTypeOrSelf(getOperands()[0].getType());
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  return "_mlir_ciface_vdups_" + elemTypeName;
}

std ::string VFBroadcastVectorOp::getOpLibraryCallName() {
  auto elemType = getElementTypeOrSelf(getOperands()[0].getType());
  std::string elemTypeName = hivm::util::getTypeName(getLoc(), elemType);
  return "_mlir_ciface_vdup_" + elemTypeName;
}
//===----------------------------------------------------------------------===//
// override Interface Method `getOpLibraryCallInputs`
//===----------------------------------------------------------------------===//

SmallVector<Value> VFSIntToFpOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = getOperands();
  auto rnd = getRnd();
  int rndCst = rnd.has_value() ? static_cast<int>(rnd.value()) : 0;
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(rndCst));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFUIntToFpOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = getOperands();
  auto rnd = getRnd();
  int rndCst = rnd.has_value() ? static_cast<int>(rnd.value()) : 0;
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(rndCst));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFFpToSIntOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = getOperands();
  auto rndCst = static_cast<uint32_t>(getRnd());
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(rndCst));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFFpToUIntOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = getOperands();
  auto rndCst = static_cast<uint32_t>(getRnd());
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(rndCst));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFVCIOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = {getOperand()};
  auto incP = static_cast<uint32_t>(getIncreaseP());
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(incP));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFBroadcastVectorOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs = getOperands();
  auto rndCst = static_cast<uint32_t>(getLow());
  Value rndVal =
      b.create<arith::ConstantOp>(getLoc(), b.getI32IntegerAttr(rndCst));
  inputs.push_back(rndVal);
  return inputs;
}

SmallVector<Value> VFLoadOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs;
  Value base = getBase();
  inputs.push_back(base);
  // compute linear offset from indices and strides
  Value offset =
      hivmave::computeLinearMemRefOffset(b, getLoc(), base, getIndices(),
                                         b.getI64Type());
  inputs.push_back(offset);

  return inputs;
}

SmallVector<Value> VFMaskedStoreOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs;
  Value base = getBase();
  inputs.push_back(base);
  // compute linear offset from indices and strides
  Value offset =
      hivmave::computeLinearMemRefOffset(b, getLoc(), base, getIndices(),
                                         b.getI64Type());
  inputs.push_back(offset);
  if (getPattern() == StoreDist::ONEPT_B64 || !(*this)->hasAttr("ave.unaligned_ub_access")) {
    inputs.push_back(getMask());
  }
  inputs.push_back(getVal());
  return inputs;
}

SmallVector<Value> VFGatherOp::getOpLibraryCallInputs(OpBuilder &b) {
  SmallVector<Value> inputs;
  inputs.push_back(getBase());
  Value offset =
      hivmave::computeLinearMemRefOffset(b, getLoc(), getBase(), getIndices(),
                                         b.getI64Type());
  inputs.push_back(offset);
  inputs.push_back(getIndexVec());
  inputs.push_back(getMask());
  return inputs;
}

//===----------------------------------------------------------------------===//
// AVEOps Method
//===----------------------------------------------------------------------===//

static bool isFullVectorRegister(VectorType type) {
  return type.getRank() == 1 && !type.isScalable() &&
         type.getNumElements() * type.getElementTypeBitWidth() ==
             hivm::util::VL_BITS;
}

LogicalResult VFLoadOp::verify() {
  unsigned rank = static_cast<unsigned>(getMemRefType().getRank());
  if (getIndices().size() != rank) {
    return emitOpError("requires ") << rank << " indices";
  }
  if (getPattern() == LoadDist::DINTLV_B16 ||
      getPattern() == LoadDist::DINTLV_B32) {
    auto ty = dyn_cast<VectorType>(getRes().getType());
    unsigned width = getPattern() == LoadDist::DINTLV_B16 ? 16 : 32;
    if (!ty || !getRes1() || getRes1().getType() != ty ||
        ty.getElementTypeBitWidth() != width || !isFullVectorRegister(ty))
      return emitOpError("deinterleaving load requires two matching 2048-bit "
                         "registers with the distribution's element width");
    Type srcElem = getMemRefType().getElementType();
    if (!srcElem.isIntOrFloat() || srcElem.getIntOrFloatBitWidth() != width)
      return emitOpError("deinterleaving load requires a source element width "
                         "matching the distribution");
  } else if (getRes1()) {
    return emitOpError("a second result requires DINTLV_B16 or DINTLV_B32");
  }
  return success();
}

// Simplify the following pattern:
// ```
//  %0 = hivm.hir.ave.pge <b8> <ALL>, %1 : !hivm.mask<64xb8, planar, 0>
//  %1 = hivm.hir.ave.preg.cast %0 :
//     !hivm.mask<64xb8, planar, 0> to !hivm.preg<64xb16, planar, 0>
// ```
// into
// ```
//  %1 = hivm.hidden.pge <b16> <ALL>, %1 : !hivm.mask<64xb16, planar, 0>
// ```
struct SimplifyPregTypeCastPattern : public OpRewritePattern<VFPregTypeCastOp> {
  using OpRewritePattern<VFPregTypeCastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(VFPregTypeCastOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getSrc();
    auto resType = mlir::dyn_cast<AVE_MaskTypeType>(op.getRes().getType());
    auto definingOp = src.getDefiningOp();

    if (isa<VFPgeOp>(definingOp)) {
      auto pgeOp = cast<VFPgeOp>(definingOp);
      rewriter.replaceOpWithNewOp<VFPgeOp>(op, resType, pgeOp.getPatternAttr());
      rewriter.eraseOp(pgeOp);

      return success();
    } else if (isa<VFPltOp>(definingOp)) {
      auto pltOp = cast<VFPltOp>(definingOp);
      rewriter.replaceOpWithNewOp<VFPltOp>(
          op, resType, pltOp.getNewTrueShape().getType(), pltOp.getTrueShape());
      rewriter.eraseOp(pltOp);

      return success();
    } else {
      return failure();
    }
  }
};

void hivmave::VFPregTypeCastOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<SimplifyPregTypeCastPattern>(context);
}

bool hivmave::isAllTrueMask(Value mask) {
  if (auto pge = mask.getDefiningOp<VFPgeOp>()) {
    auto maskTy = dyn_cast<VectorType>(pge.getType());
    if (!maskTy)
      return false;
    if (pge.getPattern() == PgePattern::ALL)
      return true;
    // Only plain VLn patterns prove a lane count without extra attributes.
    StringRef pattern = stringifyPgePattern(pge.getPattern());
    int64_t lanes;
    return pattern.consume_front("VL") && !pattern.getAsInteger(10, lanes) &&
           lanes == maskTy.getNumElements();
  }
  if (auto cst = mask.getDefiningOp<arith::ConstantOp>()) {
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    return dense && dense.getType().getElementType().isInteger(1) &&
           dense.isSplat() && dense.getSplatValue<bool>();
  }
  return false;
}

//===----------------------------------------------------------------------===//
// VFAddsOp canonicalization
//===----------------------------------------------------------------------===//

// Fold identity vadds where scalar is 0 and the mask is all-true:
//   ave.hir.vadds %vec, %cst_0, %all_true_mask -> %vec
// With a partial mask the inactive lanes must still be zeroed, so the op
// cannot be replaced by %vec.
struct IdentityVFAddsOpPattern : public OpRewritePattern<VFAddsOp> {
  using OpRewritePattern<VFAddsOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(VFAddsOp op,
                                PatternRewriter &rewriter) const override {
    auto scalar = op.getScalar();
    auto constOp = scalar.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
      return failure();

    auto constValue = constOp.getValue();
    // utils::isConst only matches +0.0 (bitwise equality), so the untightened
    // pattern folds `vadds(x, +0.0)`, which turns x = -0.0 into +0.0. On
    // Ascend950 where strict float-zero folding is enforced, only fold a
    // floating-point negative zero (a true additive identity); integer zero
    // stays foldable. Other targets keep the historical fold.
    auto funcOp = op->getParentOfType<func::FuncOp>();
    auto moduleOp = funcOp ? funcOp->getParentOfType<ModuleOp>() : nullptr;
    bool strictFloatZero = moduleOp && hacc::utils::isAscend950(moduleOp);
    bool isZero = false;
    if (isa<FloatType>(constValue.getType())) {
      if (strictFloatZero) {
        if (auto floatAttr = dyn_cast<FloatAttr>(constValue))
          isZero = floatAttr.getValue().isNegZero();
      } else {
        isZero = utils::isConst<FloatAttr, float_t>(constValue, 0.0);
      }
    } else if (isa<IntegerType>(constValue.getType())) {
      isZero = utils::isConst<IntegerAttr, int64_t>(constValue, 0);
    }
    if (!isZero || !isAllTrueMask(op.getMask()))
      return failure();

    rewriter.replaceOp(op, op.getVec());
    return success();
  }
};

void hivmave::VFAddsOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<IdentityVFAddsOpPattern>(context);
}

LogicalResult VFExtSIOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isSignlessInteger(8) && outType.isSignlessInteger(16)) ||
      (inType.isSignlessInteger(16) && outType.isSignlessInteger(32)) ||
      (inType.isSignlessInteger(32) && outType.isSignlessInteger(64)))
    supported = getPart().has_value() && !getPp().has_value();
  else if (inType.isSignlessInteger(8) && outType.isSignlessInteger(32))
    supported = !getPart().has_value() && getPp().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #pp, please check ISA");
}

LogicalResult VFExtUIOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isSignlessInteger(8) && outType.isSignlessInteger(16)) ||
      (inType.isSignlessInteger(16) && outType.isSignlessInteger(32)) ||
      (inType.isSignlessInteger(32) && outType.isSignlessInteger(64)))
    supported = getPart().has_value() && !getPp().has_value();
  else if (inType.isSignlessInteger(8) && outType.isSignlessInteger(32))
    supported = !getPart().has_value() && getPp().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #pp, please check ISA");
}

LogicalResult VFTruncIOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isSignlessInteger(16) && outType.isSignlessInteger(8)) ||
      (inType.isSignlessInteger(32) && outType.isSignlessInteger(16)) ||
      (inType.isSignlessInteger(64) && outType.isSignlessInteger(32)))
    supported = getPart().has_value() && !getPp().has_value();
  else if (inType.isSignlessInteger(32) && outType.isSignlessInteger(8))
    supported = !getPart().has_value() && getPp().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #pp, please check ISA");
}

static bool isValidPredicateType(Type type) {
  auto vecType = dyn_cast<VectorType>(type);
  return vecType && vecType.getRank() == 1 && !vecType.isScalable() &&
         vecType.getElementType().isSignlessInteger(1) &&
         (vecType.getNumElements() == 64 || vecType.getNumElements() == 128 ||
          vecType.getNumElements() == 256);
}

void PregPackOp::build(OpBuilder &builder, OperationState &state, Value src,
                       int32_t part) {
  auto type = cast<VectorType>(src.getType());
  build(builder, state,
        VectorType::get({2 * type.getNumElements()}, builder.getI1Type()), src,
        builder.getI32IntegerAttr(part));
}

void PregUnpackOp::build(OpBuilder &builder, OperationState &state, Value src,
                         int32_t part) {
  auto type = cast<VectorType>(src.getType());
  build(builder, state,
        VectorType::get({type.getNumElements() / 2}, builder.getI1Type()), src,
        builder.getI32IntegerAttr(part));
}

LogicalResult PregPackOp::verify() {
  auto srcType = cast<VectorType>(getSrc().getType());
  auto resType = cast<VectorType>(getRes().getType());
  if (!isValidPredicateType(srcType) || !isValidPredicateType(resType))
    return emitOpError("requires fixed 64/128/256-lane predicates");
  if (resType.getNumElements() != srcType.getNumElements() * 2)
    return emitOpError("requires a factor-of-two logical lane change");
  if (getPart() != 0 && getPart() != 1)
    return emitOpError("part must be 0 (lower) or 1 (higher)");
  return success();
}

LogicalResult PregUnpackOp::verify() {
  auto srcType = cast<VectorType>(getSrc().getType());
  auto resType = cast<VectorType>(getRes().getType());
  if (!isValidPredicateType(srcType) || !isValidPredicateType(resType))
    return emitOpError("requires fixed 64/128/256-lane predicates");
  if (resType.getNumElements() * 2 != srcType.getNumElements())
    return emitOpError("requires a factor-of-two logical lane change");
  if (getPart() != 0 && getPart() != 1)
    return emitOpError("part must be 0 (lower) or 1 (higher)");
  return success();
}

LogicalResult PregInterleaveOp::verify() {
  if (!isValidPredicateType(getSrc0().getType()))
    return emitOpError("requires fixed 64/128/256-lane predicates");
  return success();
}

LogicalResult PregDeinterleaveOp::verify() {
  if (!isValidPredicateType(getSrc0().getType()))
    return emitOpError("requires fixed 64/128/256-lane predicates");
  return success();
}

// Layout analysis annotates vector types. Logical shape verification must not
// reject those annotations before remove-vector-layout-attr runs.
static bool sameLogicalVectorType(VectorType lhs, VectorType rhs) {
  return lhs.getShape() == rhs.getShape() &&
         lhs.getElementType() == rhs.getElementType() &&
         lhs.getScalableDims() == rhs.getScalableDims();
}

static LogicalResult verifyRegisterMask(Operation *op, VectorType src,
                                        Value mask) {
  auto maskType = dyn_cast<VectorType>(mask.getType());
  auto i1 = IntegerType::get(op->getContext(), 1);
  if (!maskType ||
      !sameLogicalVectorType(maskType, VectorType::get(src.getShape(), i1)))
    return op->emitOpError("mask must have the source logical lane count");
  return success();
}

LogicalResult VFRegisterGatherOp::verify() {
  auto srcType = cast<VectorType>(getSrc().getType());
  Type elem = srcType.getElementType();
  if (!(elem.isSignlessInteger(8) || elem.isSignlessInteger(16) ||
        elem.isSignlessInteger(32) || elem.isF16() || elem.isBF16() ||
        elem.isF32() || isa<Float8E4M3FNType, Float8E5M2Type>(elem)) ||
      !isFullVectorRegister(srcType))
    return emitOpError("requires a full 8/16/32-bit register");
  auto indexType = VectorType::get(
      srcType.getShape(),
      IntegerType::get(getContext(), srcType.getElementTypeBitWidth()));
  if (!sameLogicalVectorType(cast<VectorType>(getIndex().getType()), indexType))
    return emitOpError(
        "indices must be signless integers matching source width and lanes");
  if (failed(verifyRegisterMask(*this, srcType, getMask())))
    return failure();
  if (auto constant = getIndex().getDefiningOp<arith::ConstantOp>()) {
    if (auto values = dyn_cast<DenseIntElementsAttr>(constant.getValue()))
      for (const APInt &index : values.getValues<APInt>())
        if (index.uge(srcType.getNumElements()))
          return emitOpError("every index must be in [0, source lanes), "
                             "including inactive lanes");
  }
  return success();
}

void GroupReductionOp::build(OpBuilder &builder, OperationState &state,
                             CombiningKind kind, Value src, Value mask,
                             hivm::TypeFn castHint) {
  auto type = cast<VectorType>(src.getType());
  auto resType = type;
  if (kind == CombiningKind::ADD && type.getElementType().isInteger(16))
    resType = VectorType::get({64}, builder.getI32Type());
  build(builder, state, resType, kind, src, mask, castHint);
}

LogicalResult GroupReductionOp::verify() {
  auto srcType = cast<VectorType>(getSrc().getType());
  Type elem = srcType.getElementType();
  if (!(elem.isSignlessInteger(16) || elem.isSignlessInteger(32) ||
        elem.isF16() || elem.isF32()) ||
      !isFullVectorRegister(srcType))
    return emitOpError("requires a full i16/i32/f16/f32 register");
  if (getKind() != CombiningKind::ADD && getKind() != CombiningKind::MIN &&
      getKind() != CombiningKind::MAX)
    return emitOpError(
        "supports only add/min/max; use cast for integer signedness");
  if (getCast() != hivm::TypeFn::cast_signed &&
      getCast() != hivm::TypeFn::cast_unsigned)
    return emitOpError("cast must select signed or unsigned interpretation");
  if (isa<FloatType>(elem) && getCast() != hivm::TypeFn::cast_signed)
    return emitOpError("floating-point sources require cast_signed");
  auto expected = srcType;
  if (getKind() == CombiningKind::ADD && elem.isInteger(16))
    expected = VectorType::get({64}, IntegerType::get(getContext(), 32));
  if (!sameLogicalVectorType(cast<VectorType>(getRes().getType()), expected))
    return emitOpError("result must preserve source type, except i16 add "
                       "returns vector<64xi32>");
  return verifyRegisterMask(*this, srcType, getMask());
}

LogicalResult VFVpackOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();

  if ((inType.isSignlessInteger(16) && outType.isSignlessInteger(8)) ||
      (inType.isSignlessInteger(32) && outType.isSignlessInteger(16)))
    return success();

  return emitOpError("Invalid element type combination for vpack, only "
                     "b16->b8 and b32->b16 narrowing are supported");
}

LogicalResult VFExtFOp::verify() {
  if (getElementTypeOrSelf(getSrc().getType()).isF16() &&
      getElementTypeOrSelf(getRes().getType()).isBF16()) {
    if (getPart() != VCVT_PartType::PART_EVEN)
      return emitOpError("FP16 to BF16 conversion requires part_even");
    auto src = dyn_cast<VectorType>(getSrc().getType());
    auto dst = dyn_cast<VectorType>(getRes().getType());
    if (!src || !dst || !isFullVectorRegister(src) ||
        !isFullVectorRegister(dst))
      return emitOpError("FP16 to BF16 conversion requires 128 lanes");
    return verifyRegisterMask(*this, src, getMask());
  }
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  if (isa<HiFloat8Type>(getElementTypeOrSelf(getSrc().getType())) &&
      !getElementTypeOrSelf(getRes().getType()).isF32())
    return emitOpError("HiFloat8 extension requires an FP32 result");
#endif
  return success();
}

LogicalResult VFTruncFOp::verify() {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  bool toHiFloat8 = isa<HiFloat8Type>(getElementTypeOrSelf(getRes().getType()));
  auto round = getRnd();
  if (toHiFloat8) {
    if (!getElementTypeOrSelf(getSrc().getType()).isF32())
      return emitOpError("HiFloat8 truncation requires an FP32 input");
    if (round != hivm::RoundMode::ROUND && round != hivm::RoundMode::HYBRID)
      return emitOpError("HiFloat8 supports only ROUND or HYBRID");
  } else if (round == hivm::RoundMode::HYBRID) {
    return emitOpError("HYBRID rounding requires a HiFloat8 result");
  }
#endif
  return success();
}

LogicalResult VFFpToSIntOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isF32() &&
       (outType.isSignlessInteger(64) || outType.isSignlessInteger(16))) ||
      (inType.isF16() && outType.isSignlessInteger(8)) ||
      (inType.isBF16() && outType.isSignlessInteger(32)))
    supported = getPart().has_value() && getSat().has_value();
  else if ((inType.isF32() && outType.isSignlessInteger(32)) ||
           (inType.isF16() && outType.isSignlessInteger(16)))
    supported = !getPart().has_value() && getSat().has_value();
  else if (inType.isF16() && outType.isSignlessInteger(32))
    supported = getPart().has_value() && !getSat().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #sat, please check ISA");
}

LogicalResult VFSIntToFpOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isSignlessInteger(8) && outType.isF16()) ||
      (inType.isSignlessInteger(16) && outType.isF32()))
    supported = getPart().has_value() && !getRnd().has_value();
  else if ((inType.isSignlessInteger(16) && outType.isF16()) ||
           (inType.isSignlessInteger(32) && outType.isF32()))
    supported = !getPart().has_value() && getRnd().has_value();
  else if (inType.isSignlessInteger(64) && outType.isF32())
    supported = getPart().has_value() && getRnd().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #rnd, please check ISA");
}

LogicalResult VFUIntToFpOp::verify() {
  Type inType = cast<VectorType>(getSrc().getType()).getElementType();
  Type outType = cast<VectorType>(getRes().getType()).getElementType();
  bool supported = true;

  if ((inType.isSignlessInteger(8) && outType.isF16()))
    supported = getPartAttr() && !getRnd().has_value();
  else if ((inType.isSignlessInteger(64) && outType.isF32()))
    supported = getPartAttr() && getRnd().has_value();
  else
    return emitOpError("The conversion is not supported.");

  if (supported)
    return success();

  return emitOpError("Improper setting of #part and #rnd.");
}

LogicalResult VFBlockGatherOp::verify() {
  auto baseType = cast<MemRefType>(getBase().getType());
  if (getIndices().size() != static_cast<size_t>(baseType.getRank()))
    return emitOpError("requires one scalar index per buffer dimension");
  return success();
}
