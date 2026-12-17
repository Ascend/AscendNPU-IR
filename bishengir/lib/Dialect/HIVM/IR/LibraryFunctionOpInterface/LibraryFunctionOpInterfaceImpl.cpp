//===- LibraryFunctionOpInterfaceImpl.cpp - library function op impls -----===//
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
#include "bishengir/Dialect/HIVM/IR/Capability/DMA/CubeLoad/CubeLoadCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/IR/CustomOp/DistributedTransformUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMDialectExtension.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.h"
#include "bishengir/Dialect/HIVM/Interfaces/LibraryFunctionOpInterface.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include <algorithm>
#include <string>

#include "bishengir/Dialect/HIVM/Interfaces/LibraryFunctionOpInterface.cpp.inc"

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::hivm::detail;
using namespace mlir::hivm::util;

namespace mlir::hivm {
std::string concatVectorOpLibraryCallName(const std::string &baseCallName,
                                          int rank,
                                          const std::string &elemTypeName) {
  std::stringstream ss;
  ss << baseCallName << "_" << rank << "d"
     << "_" << elemTypeName;
  return ss.str();
}

void pushStringifiedIfSuccessPresent(std::stringstream &ss, Value val) {
  if (!val)
    return;
  FailureOr<std::string> str = stringfyConstantIntOpValue(val);
  assert(succeeded(str));
  ss << *str;
}

int getOpLibraryCallRankImpl(Operation *op, int rank) {
  assert(rank > 0 && "Invalid operand rank.");
  std::optional<int> maxOpRank =
      cast<OpWithLibraryFunction>(op).getOpLibraryMaxRank();
  assert(maxOpRank.has_value() && "Invalid max operand rank.");
  return std::min(rank, maxOpRank.value());
}

template <typename OpTy> std::string getCumOpLibraryCallName(OpTy op) {
  StringRef baseName = op.getOpName();
  ShapedType srcVecType = cast<ShapedType>(op.getSrc().getType());
  Type elemType = srcVecType.getElementType();
  int64_t cumDim = op.getCumDims()[0];

  auto mod = op->template getParentOfType<ModuleOp>();
  if (mod && hacc::utils::isRegBasedArch(mod)) {
    int rank = srcVecType.getRank();

    if constexpr (std::is_same_v<OpTy, VCumsumOp> ||
                  std::is_same_v<OpTy, VCumprodOp> ||
                  std::is_same_v<OpTy, VCummaxOp> ||
                  std::is_same_v<OpTy, VCumminOp>) {
      Type dstElemType = getElementTypeOrSelf(op.getDst());
      std::stringstream ss;
      ss << baseName.data() << "_" << rank << "d_"
         << getTypeName(op.getLoc(), elemType);
      // i32 src → i64 dst 1D dim0 has a fused SIMT symbol that folds the sext
      // into the per-thread read; other mixed shapes fall back to same-type
      // name.
      if (elemType.isInteger(32) && dstElemType.isInteger(64) && rank == 1 &&
          cumDim == 0) {
        ss << "_to_" << getTypeName(op.getLoc(), dstElemType);
      }
      ss << "_dim" << cumDim;
      // Cancellation dispatch: a cumsum adjacent to a subtraction (input or
      // result) tagged with "needs_compensation" routes to a TwoSum-compensated
      // template symbol (only the f32 shapes that have a "_comp" symbol).
      if (op->hasAttr("needs_compensation") && dstElemType.isF32() &&
          ((rank == 2 && cumDim == 0) ||
           (rank == 3 && (cumDim == 0 || cumDim == 1))))
        ss << "_comp";
      return ss.str();
    }
  }

  // Membase: 1D fp32 cumsum uses a Sklansky scalar library call to match
  // regbase floating-point addition order.
  if constexpr (std::is_same_v<OpTy, VCumsumOp>) {
    if (mod && !hacc::utils::isRegBasedArch(mod)) {
      Type dstElemType = getElementTypeOrSelf(op.getDst());
      if (isa<FloatType>(dstElemType) && dstElemType.isF32() &&
          srcVecType.getRank() == 1 && cumDim == 0 && !op.getReverse()) {
        std::stringstream ss;
        ss << baseName.data() << "_1d_" << getTypeName(op.getLoc(), elemType)
           << "_dim0";
        return ss.str();
      }
    }
  }

  bool reverse = op.getReverse();
  std::stringstream ss;
  ss << baseName.data() << (cumDim > 0 ? "_ara_" : "_ra_")
     << (reverse ? "reverse_" : "") << getTypeName(op.getLoc(), elemType);
  return ss.str();
}

std::string getVSortOpLibraryCallName(VSortOp sortOp,
                                      std::optional<bool> /*isOpsAligned*/) {
  StringRef baseName = sortOp.getOpName();
  ShapedType srcVecType = cast<ShapedType>(sortOp.getSrc().getType());
  Type elemType = srcVecType.getElementType();

  bool needSortIndex = sortOp.getDst().size() == 2;
  std::stringstream ss;
  ss << baseName.data();
  if (needSortIndex) {
    ss << "_with_index";
  }
  auto mod = sortOp->template getParentOfType<ModuleOp>();
  if (mod && hacc::utils::isRegBasedArch(mod)) {
    ss << "_" << srcVecType.getRank() << "d_"
       << getTypeName(sortOp.getLoc(), elemType);
  } else {
    ss << "_1d_" << getTypeName(sortOp.getLoc(), elemType);
  }
  return ss.str();
}

// TODO: use stringifyAddressSpace after the library call names are consistent
std::map<AddressSpace, std::string> kAddressSpace2LibraryName = {
    {AddressSpace::UB, "ubuf"},
    {AddressSpace::GM, "gm"},
    {AddressSpace::L1, "cbuf"}};

std::string getLibraryCallNameForCopyLikeOp(std::string baseCallName,
                                            Type srcType, Type dstType,
                                            Location loc, int rank) {
  auto srcScope = getHIVMAddressSpace(srcType);
  assert(kAddressSpace2LibraryName.find(srcScope) !=
             kAddressSpace2LibraryName.cend() &&
         "Unsupported src address space");
  auto dstScope = getHIVMAddressSpace(dstType);
  assert(kAddressSpace2LibraryName.find(dstScope) !=
             kAddressSpace2LibraryName.cend() &&
         "Unsupported dst address space");
  std::string srcScopeName = kAddressSpace2LibraryName.at(srcScope);
  std::string dstScopeName = kAddressSpace2LibraryName.at(dstScope);
  std::string src2DstName =
      llvm::formatv("{0}_to_{1}", srcScopeName, dstScopeName);

  std::string dataTypeStr = getTypeName(loc, getElementTypeOrSelf(srcType));
  std::string libCallDim = std::to_string(rank) + "d";

  std::string callLibraryName = llvm::formatv(
      "{0}_{1}_{2}_{3}", baseCallName, src2DstName, libCallDim, dataTypeStr);
  return callLibraryName;
}

/// Returns true when `op` copies from GM to L1 (cbuf) on a RegBase target,
/// where only 1D load templates are registered.
template <typename OpTy> bool isGMToCbufCopyOnRegBase(OpTy op) {
  auto mod = op->template getParentOfType<ModuleOp>();
  if (!mod || !hacc::utils::isRegBasedArch(mod))
    return false;
  return getHIVMAddressSpace(op.getSrc().getType()) == AddressSpace::GM &&
         getHIVMAddressSpace(op.getDst().getType()) == AddressSpace::L1;
}

template <typename OpTy>
std::string getCopyLikeOpLibraryCallName(OpTy op,
                                         std::optional<bool> /*isOpsAligned*/) {
  MemRefType srcMemref = cast<MemRefType>(op.getSrcOperandType());
  assert(srcMemref.getMemorySpace() &&
         "Source should have memory space by now.");
  int64_t rank = srcMemref.getRank();
  auto baseCallName = getLibraryCallNameForCopyLikeOp(
      op.getOpName().str(), op.getSrc().getType(), op.getDst().getType(),
      op.getLoc(), getOpLibraryCallRankImpl(op.getOperation(), rank));
  if constexpr (std::is_same_v<OpTy, CopyOp>) {
    if (!op->hasAttr(kUnalignedScalarCopyAttr))
      return baseCallName;
    auto mod = op->template getParentOfType<ModuleOp>();
    if (!mod || hacc::utils::isRegBasedArch(mod))
      return baseCallName;
    if (getHIVMAddressSpace(op.getSrc().getType()) == AddressSpace::UB &&
        getHIVMAddressSpace(op.getDst().getType()) == AddressSpace::UB)
      baseCallName += "_by_scalar";
  }
  if constexpr (std::is_same_v<OpTy, LoadOp>) {
    auto dstMemSpace = cast<MemRefType>(op.getDst().getType()).getMemorySpace();
    auto dstAddrSpace =
        dstMemSpace ? dyn_cast<AddressSpaceAttr>(dstMemSpace) : nullptr;
    if (isPreAllocationEnabled(op) && dstAddrSpace &&
        dstAddrSpace.getAddressSpace() == AddressSpace::L1)
      baseCallName += "_prealloc";
  }
  return baseCallName;
}

std::string getVCmpOpLibraryCallName(VCmpOp concreteOp,
                                     std::optional<bool> /*isOpsAligned*/) {
  StringRef modeName = stringifyCompareMode(concreteOp.getCompareMode());
  std::string baseCallName = concreteOp.getOpName().str();
  if (!(isa<ShapedType>(concreteOp.getSrc()[1].getType())))
    baseCallName = baseCallName + "s";
  baseCallName = baseCallName + "_" + modeName.str();
  Type elemType =
      getElementTypeOrSelf(concreteOp.getDpsInputs().front().getType());
  std::string elemTypeName = getTypeName(concreteOp.getLoc(), elemType);
  int rank = static_cast<int>(concreteOp.getNumLoops());
  return concatVectorOpLibraryCallName(
      baseCallName, getOpLibraryCallRankImpl(concreteOp.getOperation(), rank),
      elemTypeName);
}

std::string getVCastOpLibraryCallName(VCastOp concreteOp,
                                      std::optional<bool> /*isOpsAligned*/) {
  MemRefType srcMemref = cast<MemRefType>(concreteOp.getSingleSrc().getType());
  int rank = srcMemref.getRank();
  auto baseCallName = concreteOp.getOpName().str();
  bool tempBufferCond = srcMemref.getElementType().isInteger(1);
  std::stringstream ss;
  ss << baseCallName << "_" << concreteOp.getCastName(false) << "_"
     << getOpLibraryCallRankImpl(concreteOp.getOperation(), rank) << "d";

  auto srcType = getElementTypeOrSelf(concreteOp.getSrc()[0]);
  auto dstType = getElementTypeOrSelf(concreteOp.getDst()[0]);
  const bool isI16ToI8 = srcType.isInteger(16) && dstType.isInteger(8);
  const bool isI32ToI8 = srcType.isInteger(32) && dstType.isInteger(8);
  const bool isI32ToI16 = srcType.isInteger(32) && dstType.isInteger(16);
  const bool isI64ToI8 = srcType.isInteger(64) && dstType.isInteger(8);
  const bool isI64ToI16 = srcType.isInteger(64) && dstType.isInteger(16);
  const bool isI64ToI32 = srcType.isInteger(64) && dstType.isInteger(32);
  if ((isI32ToI8 || isI16ToI8 || isI32ToI16 || isI64ToI8 || isI64ToI16 ||
       isI64ToI32) &&
      concreteOp.getRoundMode() == hivm::RoundMode::TRUNCWITHOVERFLOW) {
    ss << "_with_overflow";
    bool disableSizeAlignForCast = false;
    if (auto funcOp = concreteOp->getParentOfType<func::FuncOp>()) {
      if (funcOp->hasAttr(hivm::DisableSizeAlignForCastAttr::name)) {
        disableSizeAlignForCast = true;
      }
    }
    // Per-op attribute set by AlignAllocSize for high-rank VCast.
    // Only honour it when the current rank is still > 3 — FlattenOps may
    // have collapsed the shape after the attribute was set.
    auto curRank = cast<ShapedType>(concreteOp.getSrc()[0].getType()).getRank();
    if (curRank > 3 &&
        concreteOp->hasAttr(hivm::DisableSizeAlignForCastAttr::name)) {
      disableSizeAlignForCast = true;
    }
    // Disable size align for overflow cast only when the cast is I32 to I8 or
    // I16 to I8
    if (disableSizeAlignForCast && (isI32ToI8 || isI16ToI8))
      ss << "_no_size_align";
  } else {
    ss << (tempBufferCond ? "_with_temp" : "_with_mode");
  }
  return ss.str();
}

std::string getVSelOpLibraryCallName(VSelOp concreteOp,
                                     std::optional<bool> /*isOpsAligned*/) {
  std::string baseCallName = concreteOp.getOpName().str();
  Type elemType =
      getElementTypeOrSelf(concreteOp.getDpsInputs().back().getType());
  std::string elemTypeName = getTypeName(concreteOp.getLoc(), elemType);
  int rank = static_cast<int>(concreteOp.getNumLoops());

  // Start off with the assumption of Scalar-Scalar Input
  std::string selectTypeName = "_ss";

  bool src0ScalarType = concreteOp.getSrc()[1].getType().isIntOrFloat();
  bool src1ScalarType = concreteOp.getSrc()[2].getType().isIntOrFloat();
  // If src0 and src1 are scalar types
  if (!src0ScalarType && !src1ScalarType) {
    selectTypeName = "_vv";
    Type condType = getElementTypeOrSelf(concreteOp.getSrc()[0].getType());
    std::string condTypeName = getTypeName(concreteOp.getLoc(), condType);
    elemTypeName = condTypeName + "_" + elemTypeName;
  }

  // If src0 is vector and src1 is scalar
  if (!src0ScalarType && src1ScalarType) {
    selectTypeName = "_vs";
  }

  // Emit error when src0 is scalar and src1 is vector
  if (src0ScalarType && !src1ScalarType) {
    selectTypeName = "_sv";
  }

  return concatVectorOpLibraryCallName(
      baseCallName + selectTypeName,
      getOpLibraryCallRankImpl(concreteOp.getOperation(), rank), elemTypeName);
}

std::string getNZ2NDOpLibraryCallName(NZ2NDOp concreteOp,
                                      std::optional<bool> /*isOpsAligned*/) {
  // check address space
  Type srcType = concreteOp.getSrc().getType();
#ifndef NDEBUG
  AddressSpace srcScope = getHIVMAddressSpace(srcType);
  assert(srcScope == AddressSpace::L1 && "src scope should be L1");
  Type dstType = concreteOp.getDst().getType();
  AddressSpace dstScope = getHIVMAddressSpace(dstType);
  assert(dstScope == AddressSpace::GM && "dst scope should be GM");
#endif
  // get dimensions
  MemRefType srcMemref = cast<MemRefType>(concreteOp.getSrcOperandType());
  std::string srcRankStr = std::to_string(srcMemref.getRank()) + "d";
  MemRefType dstMemref = cast<MemRefType>(concreteOp.getDstOperandType());
  std::string dstRankStr = std::to_string(dstMemref.getRank()) + "d";
  // get data type
  std::string dataTypeStr =
      getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
  // make library function name
  return concreteOp.getOpName().str() + "_" + srcRankStr + "_to_" + dstRankStr +
         "_" + dataTypeStr;
}

std::string getL12UBOpLibraryCallName(L12UBOp concreteOp,
                                      std::optional<bool> /*isOpsAligned*/) {
  // check address space
  Type srcType = concreteOp.getSrc().getType();
#ifndef NDEBUG
  AddressSpace srcScope = getHIVMAddressSpace(srcType);
  assert(srcScope == AddressSpace::L1 && "src scope should be L1");
  Type dstType = concreteOp.getDst().getType();
  AddressSpace dstScope = getHIVMAddressSpace(dstType);
  assert(dstScope == AddressSpace::UB && "dst scope should be UB");
#endif
  // get dimensions
  MemRefType srcMemref = cast<MemRefType>(concreteOp.getSrcOperandType());
  std::string srcRankStr = std::to_string(srcMemref.getRank()) + "d";
  MemRefType dstMemref = cast<MemRefType>(concreteOp.getDstOperandType());
  std::string dstRankStr = std::to_string(dstMemref.getRank()) + "d";
  // get data type
  std::string dataTypeStr =
      getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
  // make library function name
  return concreteOp.getOpName().str() + "_" + srcRankStr + "_to_" + dstRankStr +
         "_" + dataTypeStr;
}

std::string callNameMangleSuffix(Operation *op) {
  std::string suffix = "";
  ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
  if (!moduleOp) {
    return suffix;
  }
  TModuleCoreTypeAttr attr = dyn_cast_or_null<TModuleCoreTypeAttr>(
      moduleOp->getAttr(TModuleCoreTypeAttr::name));
  if (attr && attr.getModuleCoreType() == TModuleCoreType::MIX) {
    // getOpLibraryCallName is called in HIVMToStandard
    // where mix functions have already been splitted.
    func::FuncOp funcOp = op->getParentOfType<func::FuncOp>();
    if (!funcOp) {
      return suffix;
    }
    std::optional<TFuncCoreType> funcCoreType = queryFuncCoreType(funcOp);
    if (funcCoreType.has_value()) {
      if (funcCoreType.value() == TFuncCoreType::AIC) {
        suffix = ".cube";
      } else if (funcCoreType.value() == TFuncCoreType::AIV) {
        suffix = ".vector";
      }
    }
  }
  return suffix;
}

std::string getVGatherOpLibraryCallName(VGatherOp concreteOp,
                                        std::optional<bool> isOpsAligned) {
  StringRef baseName = concreteOp.getOpName();
  ShapedType srcVecType = cast<ShapedType>(concreteOp.getSrc().getType());
  Type elemType = srcVecType.getElementType();
  auto mod = concreteOp->template getParentOfType<ModuleOp>();
  if (mod && hacc::utils::isRegBasedArch(mod)) {
    int64_t rank = srcVecType.getRank();
    std::string elemTypeName = getTypeName(concreteOp.getLoc(), elemType);
    int libCallRank = getOpLibraryCallRankImpl(concreteOp.getOperation(),
                                               static_cast<int>(rank));
    ShapedType idxVecType = cast<ShapedType>(concreteOp.getIndices().getType());
    Type idxElemType = idxVecType.getElementType();
    std::string idxElemTypeName = getTypeName(concreteOp.getLoc(), idxElemType);
    // SIMT path: all gather operations use the SIMT template.
    // Generates: gather_simt_<dim>d_<dtype>_<itype>
    return concatVectorOpLibraryCallName(baseName.str() + "_simt", libCallRank,
                                         elemTypeName + "_" + idxElemTypeName);
  } else {
    std::stringstream ss;
    ss << baseName.data() << "_1d_"
       << getTypeName(concreteOp.getLoc(), elemType);
    return ss.str();
  }
}

std::string getVGatherMaskOpLibraryCallName(VGatherMaskOp concreteOp,
                                            std::optional<bool> isOpsAligned) {
  StringRef baseName = concreteOp.getOpName();
  ShapedType srcVecType = cast<ShapedType>(concreteOp.getSrc().getType());
  Type elemType = srcVecType.getElementType();

  std::stringstream ss;
  ss << baseName.data() << "_1d_" << getTypeName(concreteOp.getLoc(), elemType);
  return ss.str();
}

std::string getDebugOpLibraryCallName(DebugOp concreteOp,
                                      std::optional<bool> /*isOpsAligned*/) {
  // triton-ascend records the signedness of the printed value in the
  // `is_signed` array. Signless integers are printed through the unsigned
  // library entry (uint8_t/uint16_t/uint32_t) when the flag is 0.
  auto printTypeName = [&](Type elemType) -> std::string {
    auto isSignedAttr =
        concreteOp->getAttrOfType<DenseI32ArrayAttr>("is_signed");
    bool printAsUnsigned = elemType.isSignlessInteger() && isSignedAttr &&
                           !isSignedAttr.empty() && isSignedAttr[0] == 0;
    return getTypeName(concreteOp.getLoc(), elemType,
                       printAsUnsigned ? hivm::TypeFn::cast_unsigned
                                       : hivm::TypeFn::cast_signed);
  };

  std::string callName = concreteOp.getDebugtype().str();
  auto argTy = concreteOp.getArg().getType();
  if (isa<ShapedType>(argTy)) {
    auto argBufTy = cast<ShapedType>(argTy);
    int rank = argBufTy.getRank();
    std::optional<int> maybeMaxRank =
        cast<OpWithLibraryFunction>(concreteOp.getOperation())
            .getOpLibraryMaxRank();
    assert(maybeMaxRank.has_value());
    int maxOpRank = maybeMaxRank.value();
    if (rank > maxOpRank)
      concreteOp.emitError("DebugOp requires rank <= maxOpRank");
    std::string libCallDim = std::to_string(rank) + "d";
    std::string dataTypeStr = printTypeName(argBufTy.getElementType());
    callName += "_" + libCallDim + "_" + dataTypeStr;
    // get and append address space
    // when getOpLibraryCallName is called from HIVMToStandard,
    // address space should only be GM (CUBE or VEC) or UB (VEC)
    if (isa<MemRefType>(argTy)) {
      Attribute argAttr = cast<MemRefType>(argTy).getMemorySpace();
      if (!isa<AddressSpaceAttr>(argAttr))
        concreteOp.emitError("print-to-libcall cannot find mem space");
      AddressSpace argAddrSpace =
          dyn_cast<AddressSpaceAttr>(argAttr).getAddressSpace();
      if (!(argAddrSpace == AddressSpace::GM ||
            argAddrSpace == AddressSpace::UB))
        concreteOp.emitError(
            "print-to-libcall currently only supports GM and UB");
      if (argAddrSpace == AddressSpace::GM)
        callName = callName + "_" + "gm";
      else if (argAddrSpace == AddressSpace::UB)
        callName = callName + "_" + "ubuf";
    } else {
      concreteOp.emitError(
          "LibaryFunctionOpExternalModel<DebugOp>::getOpLibraryCallName should "
          "only be called with memref");
    }
  } else {
    // Note: in this case "_mlir_ciface_" won't be automatically added by
    // mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp
    std::string dataTypeStr = printTypeName(argTy);
    callName = "_mlir_ciface_" + callName + "_scalar_" + dataTypeStr;
    callName += "_gm"; // currently, scalar can choose either gm or ubuf since
                       // they currently call the same core
  }
  return callName + callNameMangleSuffix(concreteOp.getOperation());
}

void updateStringStreamForMixMatmulOp(std::stringstream &ss,
                                      hivm::MixMatmulOp mmadOp) {
  Location mmadLoc = mmadOp.getLoc();
  for (auto vecIn : mmadOp.getPostVecFuncIns()) {
    ss << "_TV" << getTypeName(mmadLoc, getElementTypeOrSelf(vecIn.getType()));
  }

  for (auto vecIn : mmadOp.getWorkspaceIns()) {
    ss << "_TW" << getTypeName(mmadLoc, getElementTypeOrSelf(vecIn.getType()));
  }
}

void updateStringStreamForMixGroupMatmulOp(std::stringstream &ss,
                                           hivm::MixGroupMatmulOp mmadOp) {
  Location mmadLoc = mmadOp.getLoc();

  const auto &vecOuts = mmadOp.getPostVecFuncOuts();
  assert(vecOuts.size() == 1);
  ss << "_TM"
     << getTypeName(mmadLoc, getElementTypeOrSelf(vecOuts[0].getType()));
  const auto &vecIns = mmadOp.getPostVecFuncIns();
  const size_t vecInsSizeConstraint = 3;
  if (vecIns.size() != vecInsSizeConstraint)
    llvm::report_fatal_error("internal error: vecInsSizeConstraint is not 3");

  ss << "_TI"
     << getTypeName(mmadLoc, getElementTypeOrSelf(vecIns[0].getType()));
  ss << "_TO"
     << getTypeName(mmadLoc, getElementTypeOrSelf(vecIns[1].getType()));
  ss << "_TG"
     << getTypeName(mmadLoc, getElementTypeOrSelf(vecIns[2].getType()));

  ss << "_TT"
     << getTypeName(mmadLoc, getElementTypeOrSelf(
                                 mmadOp.getTokensPerExpert().getType()));
  for (auto vecIn : mmadOp.getWorkspaceIns()) {
    ss << "_TW" << getTypeName(mmadLoc, getElementTypeOrSelf(vecIn.getType()));
  }
}

template <typename GlobalMmadTy>
std::string getLibraryCallNameForGlobalMmadOps(GlobalMmadTy mmadOp) {
  Location mmadLoc = mmadOp.getLoc();
  std::stringstream ss;
  ss << mmadOp.getOpName().data();

  ss << (mmadOp.getBias() ? "_" : "_X") << "bias";
  if (mmadOp.getBias())
    ss << "_TBIAS"
       << getTypeName(mmadLoc, mmadOp.getBias().getType().getElementType());

  if (mmadOp.getDescale() && mmadOp.getDescaleMode() &&
      mmadOp.getDescaleMode().value() != hivm::DescaleMode::DescaleNull) {
    switch (mmadOp.getDescaleMode().value()) {
    case hivm::DescaleMode::DescalePerChannel:
      ss << "_descalePerChannel";
      break;
    case hivm::DescaleMode::DescalePerTensor:
      ss << "_descalePerTensor";
      break;
    default:
      llvm::report_fatal_error("Unsupported descale mode");
    }
    ss << "_TDESCALE"
       << getTypeName(mmadLoc, mmadOp.getDescale().getType().getElementType());
  } else {
    ss << "_Xdescale";
  }

  ss << (mmadOp.getATranspose() ? "_" : "_X") << "transposeA"
     << (mmadOp.getBTranspose() ? "_" : "_X") << "transposeB";

  ss << "_TA" << getTypeName(mmadLoc, mmadOp.getA().getType().getElementType())
     << "_TB" << getTypeName(mmadLoc, mmadOp.getB().getType().getElementType())
     << "_TC" << getTypeName(mmadLoc, mmadOp.getC().getType().getElementType());

  if constexpr (std::is_same_v<GlobalMmadTy, hivm::MixMatmulOp>) {
    updateStringStreamForMixMatmulOp(ss, mmadOp);
  } else if constexpr (std::is_same_v<GlobalMmadTy, hivm::MixGroupMatmulOp>) {
    updateStringStreamForMixGroupMatmulOp(ss, mmadOp);
  }

  if (mmadOp.getTilingParams()) {
    ss << "_TT"
       << getTypeName(mmadLoc,
                      getElementTypeOrSelf(mmadOp.getTilingParams().getType()));
    return ss.str();
  }

  for (auto blockSize : mmadOp.getBlockSizes())
    pushStringifiedIfSuccessPresent(ss, blockSize);

  for (auto processSize : mmadOp.getProcessSizes())
    pushStringifiedIfSuccessPresent(ss, processSize);

  pushStringifiedIfSuccessPresent(ss, mmadOp.getSwizzleOffset());
  pushStringifiedIfSuccessPresent(ss, mmadOp.getSwizzleDirection());
  pushStringifiedIfSuccessPresent(ss, mmadOp.getEpiloguePTiles());

  return ss.str();
}

template <typename GlobalMixMatmulTy>
std::string
getLibraryCallNameForGlobalMixMatmulOps(GlobalMixMatmulTy mixMatmulOp) {
  std::string baseCallName =
      getLibraryCallNameForGlobalMmadOps<GlobalMixMatmulTy>(mixMatmulOp);
  std::stringstream ss;
  ss << baseCallName;
  if (mixMatmulOp.getCommParams()) {
    ss << "_TC"
       << getTypeName(
              mixMatmulOp.getLoc(),
              getElementTypeOrSelf(mixMatmulOp.getCommParams().getType()));
  }

  // Append core type at the end.
  auto coreType =
      mixMatmulOp->template getParentOfType<func::FuncOp>()->getAttr(
          TFuncCoreTypeAttr::name);
  auto coreTypeAttr = dyn_cast<hivm::TFuncCoreTypeAttr>(coreType);
  switch (coreTypeAttr.getFuncCoreType()) {
  case hivm::TFuncCoreType::AIV:
    ss << std::string(kMixFuncAivSuffix);
    break;
  case hivm::TFuncCoreType::AIC:
    ss << std::string(kMixFuncAicSuffix);
    break;
  default:
    llvm::report_fatal_error("Unsupported CoreType");
  }
  return ss.str();
}

} // namespace mlir::hivm

//===----------------------------------------------------------------------===//
// InferMaxRankExternalModel
//===----------------------------------------------------------------------===//

template <typename ConcreteOp>
struct InferMaxRankExternalModel
    : public OpWithLibraryFunction::ExternalModel<
          InferMaxRankExternalModel<ConcreteOp>, ConcreteOp> {
  std::string getOpLibraryCallName(Operation *op,
                                   std::optional<bool> isOpsAligned) const {
    llvm::report_fatal_error("Not implemented");
  }

  std::optional<int> getOpLibraryMaxRank(Operation *op) const {
    return inferOpLibraryMaxRank(op);
  }

  int getOpLibraryCallRank(Operation *op, int rank) const {
    return getOpLibraryCallRankImpl(op, rank);
  }

  int inferOpLibraryMaxRank(Operation *op) const {
    llvm::report_fatal_error("Not implemented");
  }
};

//===----------------------------------------------------------------------===//
// StaticMaxRankExternalModel
//===----------------------------------------------------------------------===//

template <typename ConcreteOp, int MaxRank>
struct StaticMaxRankExternalModel
    : public OpWithLibraryFunction::ExternalModel<
          StaticMaxRankExternalModel<ConcreteOp, MaxRank>, ConcreteOp> {
  std::string getOpLibraryCallName(Operation *op,
                                   std::optional<bool> isOpsAligned) const {
    ConcreteOp concreteOp = cast<ConcreteOp>(op);
    auto mod = concreteOp->template getParentOfType<ModuleOp>();
    auto isRegBased = mod && hacc::utils::isRegBasedArch(mod);
    // Op-specific impl.
    if (isRegBased) {
      if constexpr (std::is_same_v<ConcreteOp, VCummaxOp> ||
                    std::is_same_v<ConcreteOp, VCumminOp>) {
        return getCumOpLibraryCallName(concreteOp);
      }
    }
    if constexpr (std::is_same_v<ConcreteOp, VCumsumOp> ||
                  std::is_same_v<ConcreteOp, VCumprodOp> ||
                  std::is_same_v<ConcreteOp, VCummaxOp> ||
                  std::is_same_v<ConcreteOp, VCumminOp>) {
      return getCumOpLibraryCallName(concreteOp);
    }
    if constexpr (std::is_same_v<ConcreteOp, VSortOp>) {
      return getVSortOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, LoadOp> ||
                  std::is_same_v<ConcreteOp, StoreOp> ||
                  std::is_same_v<ConcreteOp, CopyOp>) {
      return getCopyLikeOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, VCmpOp>) {
      return getVCmpOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, VCastOp>) {
      return getVCastOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, VSelOp>) {
      return getVSelOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, NZ2NDOp>) {
      return getNZ2NDOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, L12UBOp>) {
      return getL12UBOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, VGatherOp>) {
      return getVGatherOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, VGatherMaskOp>) {
      return getVGatherMaskOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (std::is_same_v<ConcreteOp, IndirectStoreOp>) {
      auto offsetType = cast<ShapedType>(concreteOp.getOffsets().getType());
      int rank = offsetType.getRank();
      std::string libCallDim = std::to_string(rank) + "d";
      std::string hasMaskStr = concreteOp.getMask() ? "" : "_no_mask";
      Type srcType = concreteOp.getSrc().getType();
      std::string srcTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
      std::string offsetTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(offsetType));
      return concreteOp.getOpName().str() + hasMaskStr + "_" + libCallDim +
             "_" + srcTypeStr + "_" + offsetTypeStr;
    }
    if (isRegBased) {
      if constexpr (std::is_same_v<ConcreteOp, IndirectLoadOp>) {
        auto offsetType = cast<ShapedType>(concreteOp.getOffsets().getType());
        int rank = offsetType.getRank();
        std::string libCallDim = std::to_string(rank) + "d";
        Type srcType = concreteOp.getSrc().getType();
        std::string srcTypeStr =
            getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
        std::string offsetTypeStr =
            getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(offsetType));
        std::string otherTypeStr;
        if (auto other = concreteOp.getOther()) {
          Type otherType = other.getType();
          otherTypeStr =
              getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(otherType));
        }
        std::string name = concreteOp.getOpName().str() +
                           (concreteOp.getIsVolatile() ? "" : "_nonvolatile") +
                           "_" + libCallDim + "_" + srcTypeStr + "_" +
                           offsetTypeStr;
        if (!otherTypeStr.empty() && otherTypeStr != srcTypeStr)
          name += "_" + otherTypeStr;
        return name;
      }
      if constexpr (std::is_same_v<ConcreteOp, StrideLoadOp>) {
        auto dstType = cast<ShapedType>(concreteOp.getDst().getType());
        int rank = dstType.getRank();
        std::string libCallDim = std::to_string(rank) + "d";
        Type srcType = concreteOp.getSrc().getType();
        std::string srcTypeStr =
            getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
        std::string indexTypeStr =
            getTypeName(concreteOp.getLoc(), concreteOp.getOffset().getType());
        return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
               srcTypeStr + "_" + indexTypeStr;
      }
      if constexpr (std::is_same_v<ConcreteOp, StrideStoreOp>) {
        auto srcType = cast<ShapedType>(concreteOp.getSrc().getType());
        int rank = srcType.getRank();
        std::string libCallDim = std::to_string(rank) + "d";
        std::string srcTypeStr =
            getTypeName(concreteOp.getLoc(), srcType.getElementType());
        std::string indexTypeStr =
            getTypeName(concreteOp.getLoc(), concreteOp.getOffset().getType());
        return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
               srcTypeStr + "_" + indexTypeStr;
      }
    }
    if constexpr (std::is_same_v<ConcreteOp, EmbeddingGatherOp>) {
      auto idxType = cast<ShapedType>(concreteOp.getIndex().getType());
      int rank = idxType.getRank();
      std::string libCallDim = std::to_string(rank) + "d";
      Type srcType = concreteOp.getSrc().getType();
      std::string srcTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
      std::string idxTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(idxType));
      return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
             srcTypeStr + "_" + idxTypeStr;
    }
    if constexpr (std::is_same_v<ConcreteOp, GatherTOp>) {
      auto idxType = cast<ShapedType>(concreteOp.getIndex().getType());
      int rank = idxType.getRank();
      std::string libCallDim = std::to_string(rank) + "d";
      Type srcType = concreteOp.getSrc().getType();
      std::string srcTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(srcType));
      Type indexType = concreteOp.getIndex().getType();
      std::string idxTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(indexType));
      return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
             srcTypeStr + "_" + idxTypeStr;
    }
    if constexpr (std::is_same_v<ConcreteOp, IndexPutOp>) {
      auto valueType = dyn_cast<ShapedType>(concreteOp.getValue().getType());
      if (!valueType)
        llvm::report_fatal_error("IndexPutOp value must be a ShapedType");
      int rank = valueType.getRank();
      std::string libCallDim = std::to_string(rank) + "d";
      Type dstType = concreteOp.getDst().getType();
      std::string dstTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(dstType));
      Type indexType = concreteOp.getIndex().getType();
      std::string indexTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(indexType));
      return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
             dstTypeStr + "_" + indexTypeStr;
    }
    if constexpr (std::is_same_v<ConcreteOp, ScatterTOp>) {
      auto indexTileType =
          cast<ShapedType>(concreteOp.getIndexTile().getType());
      int rank = indexTileType.getRank();
      std::string libCallDim = std::to_string(rank) + "d";
      std::string indexTileTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(indexTileType));

      Type valueType = concreteOp.getValue().getType();
      std::string valueTypeStr =
          getTypeName(concreteOp.getLoc(), getElementTypeOrSelf(valueType));

      return concreteOp.getOpName().str() + "_" + libCallDim + "_" +
             valueTypeStr + "_" + indexTileTypeStr;
    }
    if constexpr (std::is_same_v<ConcreteOp, DebugOp>) {
      return getDebugOpLibraryCallName(concreteOp, isOpsAligned);
    }
    if constexpr (!std::is_same_v<ConcreteOp, DebugOp> &&
                  !std::is_same_v<ConcreteOp, EmbeddingGatherOp> &&
                  !std::is_same_v<ConcreteOp, GatherTOp> &&
                  !std::is_same_v<ConcreteOp, IndexPutOp> &&
                  !std::is_same_v<ConcreteOp, ScatterTOp>) {
      // Wrap the default impl. in this if constexpr branch because we want to
      // utilize `if constexpr`
      std::string baseCallName = concreteOp.getOpName().str();
      std::string suffix = "";
      if (op->hasTrait<OpTrait::ElementwiseNaryOpTrait<2>::Impl>()) {
        if constexpr (std::is_same_v<ConcreteOp, VDivOp> ||
                      std::is_same_v<ConcreteOp, VSubOp>) {
          bool src0ScalarType =
              concreteOp.getDpsInputOperand(0)->get().getType().isIntOrFloat();
          bool src1ScalarType =
              concreteOp.getDpsInputOperand(1)->get().getType().isIntOrFloat();
          if (!src0ScalarType && src1ScalarType) {
            suffix = "_vs";
          }
          if (src0ScalarType && !src1ScalarType) {
            suffix = "_sv";
          }
          Type elemType =
              getElementTypeOrSelf(concreteOp.getDpsInputs().back().getType());
          std::string elemTypeName = getTypeName(concreteOp.getLoc(), elemType);
          if (isRegBased) {
            hivm::TypeFn casting = hivm::TypeFn::cast_signed;
            if constexpr (std::is_same_v<ConcreteOp, VDivOp>) {
              casting = concreteOp.getIsSigned() ? hivm::TypeFn::cast_signed
                                                 : hivm::TypeFn::cast_unsigned;
            }
            elemTypeName = getTypeName(concreteOp.getLoc(), elemType, casting);
          }
          int rank = static_cast<int>(concreteOp.getNumLoops());
          return concatVectorOpLibraryCallName(baseCallName + suffix,
                                               getOpLibraryCallRank(op, rank),
                                               elemTypeName);
        } else {
          if (!(isa<ShapedType>(
                  concreteOp.getDpsInputOperand(1)->get().getType())))
            suffix = "s_vs";
        }
      }
      Type elemType =
          getElementTypeOrSelf(concreteOp.getDpsInits().front().getType());
      std::string elemTypeName;
      if constexpr (std::is_same_v<ConcreteOp, VShROp>) {
        // The signless element type alone cannot distinguish logical from
        // arithmetic right shift; select the unsigned/signed template from
        // VShROp::is_signed for the A3 template call.
        hivm::TypeFn casting = concreteOp.getIsSigned()
                                   ? hivm::TypeFn::cast_signed
                                   : hivm::TypeFn::cast_unsigned;
        elemTypeName = getTypeName(concreteOp.getLoc(), elemType, casting);
      } else {
        elemTypeName = getTypeName(concreteOp.getLoc(), elemType);
      }
      int rank = static_cast<int>(concreteOp.getNumLoops());
      return concatVectorOpLibraryCallName(
          baseCallName + suffix, getOpLibraryCallRank(op, rank), elemTypeName);
    }
  }

  std::optional<int> getOpLibraryMaxRank(Operation *op) const {
    return MaxRank;
  }

  int getOpLibraryCallRank(Operation *op, int rank) const {
    return getOpLibraryCallRankImpl(op, rank);
  }
};

//===----------------------------------------------------------------------===//
// NoMaxRankExternalModel
//===----------------------------------------------------------------------===//

template <typename ConcreteOp>
struct NoMaxRankExternalModel
    : public OpWithLibraryFunction::ExternalModel<
          NoMaxRankExternalModel<ConcreteOp>, ConcreteOp> {
  std::string getOpLibraryCallName(Operation *op,
                                   std::optional<bool> isOpsAligned) const;

  std::optional<int> getOpLibraryMaxRank(Operation *op) const {
    return std::nullopt;
  }

  int getOpLibraryCallRank(Operation *op, int rank) const {
    llvm::report_fatal_error("Not implemented");
  }

  int inferOpLibraryMaxRank(Operation *op) const {
    llvm::report_fatal_error("Not implemented");
  }
};

//===----------------------------------------------------------------------===//
// NoLibCallExternalModel
//===----------------------------------------------------------------------===//

template <typename ConcreteOp>
struct NoLibCallExternalModel
    : public OpWithLibraryFunction::ExternalModel<
          NoLibCallExternalModel<ConcreteOp>, ConcreteOp> {
  std::string getOpLibraryCallName(Operation *op,
                                   std::optional<bool> isOpsAligned) const {
    llvm::report_fatal_error("This op has no library function.");
  }

  std::optional<int> getOpLibraryMaxRank(Operation *op) const {
    llvm::report_fatal_error("This op has no library function.");
  }

  int getOpLibraryCallRank(Operation *op, int rank) const {
    llvm::report_fatal_error("This op has no library function.");
  }

  int inferOpLibraryMaxRank(Operation *op) const {
    llvm::report_fatal_error("This op has no library function.");
  }
};

//===----------------------------------------------------------------------===//
// VGatherOp
//===----------------------------------------------------------------------===//

template <>
int InferMaxRankExternalModel<VGatherOp>::inferOpLibraryMaxRank(
    Operation *operation) const {
  auto module = operation->getParentOfType<ModuleOp>();
  // Membase only provides the 1D gather template. Higher-dimensional gathers
  // must be lowered to outer loops around that template call. Regbase provides
  // native gather templates up to 5D.
  return module && hacc::utils::isRegBasedArch(module) ? 5 : 1;
}

template <>
std::string InferMaxRankExternalModel<VGatherOp>::getOpLibraryCallName(
    Operation *operation, std::optional<bool> isOpsAligned) const {
  return getVGatherOpLibraryCallName(cast<VGatherOp>(operation), isOpsAligned);
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

template <>
int InferMaxRankExternalModel<LoadOp>::inferOpLibraryMaxRank(
    Operation *operation) const {
  // RegBase only provides the 1D GM->L1 (cbuf) load template. Higher-rank
  // copies must be lowered to outer loops around that template call; all
  // other directions keep the static 3D rank on every target.
  return isGMToCbufCopyOnRegBase(cast<LoadOp>(operation)) ? 1 : 3;
}

template <>
std::string InferMaxRankExternalModel<LoadOp>::getOpLibraryCallName(
    Operation *operation, std::optional<bool> isOpsAligned) const {
  return getCopyLikeOpLibraryCallName(cast<LoadOp>(operation), isOpsAligned);
}

//===----------------------------------------------------------------------===//
// VBrcOp
//===----------------------------------------------------------------------===//

template <>
int InferMaxRankExternalModel<VBrcOp>::inferOpLibraryMaxRank(
    Operation *operation) const {
  VBrcOp op = cast<VBrcOp>(operation);
  MemRefType dstVecType = cast<MemRefType>(op.getDst().getType());
  auto dstMemSpaceAttr = dstVecType.getMemorySpace();
  auto dstAddrSpace = cast<AddressSpaceAttr>(dstMemSpaceAttr).getAddressSpace();
  if (dstAddrSpace == AddressSpace::L1)
    return 1;

  Type srcType = op.getSrc().getType();
  int rank = dstVecType.getRank();
  if (isScalarLike(srcType))
    return 2;

  llvm::ArrayRef<int64_t> brcDims = op.getBroadcastDims();
  assert(brcDims.size() == 1 &&
         "broadcast dimensions array is not decomposed yet.");
  int brcIdx = brcDims[0];
  assert(brcIdx >= 0 && brcIdx < rank && "invalid broadcast index");
  bool lastAxis = (brcIdx == (rank - 1));
  // maxOpRank is 2d for lastAxis, 3d for firstAxis and middleAxis,
  return lastAxis ? 2 : 3;
}

template <>
std::string InferMaxRankExternalModel<VBrcOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<VBrcOp>(op);
  static std::map<AxisKind, std::string> axisKindMap = {
      {AxisKind::FIRST, "first"},
      {AxisKind::MIDDLE, "middle"},
      {AxisKind::LAST, "last"},
  };
  static std::map<AlignKind, std::string> alignKindMap = {
      {AlignKind::ALIGN, "align"},
      {AlignKind::UNALIGNED, "unalign"},
      {AlignKind::UNKNOWN, "unknown_align"},
  };
  Type srcType = concreteOp.getSrc().getType();
  Type dstType = concreteOp.getDst().getType();
  MemRefType srcVecType = dyn_cast<MemRefType>(srcType);
  MemRefType dstVecType = cast<MemRefType>(dstType);
  Type elemType = dstVecType.getElementType();
  std::stringstream ss;

  if (getHIVMAddressSpace(dstType) == hivm::AddressSpace::L1) {
    ss << "set_l1_2d_" << getTypeName(op->getLoc(), elemType);
    return ss.str();
  }

  ss << concreteOp.getOpName().data();
  const int dstRank = dstVecType.getRank();
  // get name for scalar in format brc_scalar_##type##_to_##dim##d
  if (!srcVecType) {
    assert(getElementTypeOrSelf(srcType).isIntOrFloat() &&
           "Only support scalar src");
    ss << "_scalar_" << getTypeName(op->getLoc(), srcType) << "_to_"
       << std::min(dstRank, this->inferOpLibraryMaxRank(op)) << "d";
    return ss.str();
  }

  llvm::ArrayRef<int64_t> brcDims = concreteOp.getBroadcastDims();
  assert(brcDims.size() == 1 &&
         "broadcast dimensions array is not decomposed yet");
  auto brcIdx = brcDims[0];
  auto rank = srcVecType.getRank();
  bool isBrcB8LastAxis = elemType.isInteger(8) && brcIdx == rank - 1;
  // get name for 1d vector or brc I8/I64 last axis in format brc_1d_##type##
  if (dstRank == 1 || isBrcB8LastAxis) {
    ss << "_1d_" << getTypeName(op->getLoc(), elemType);
    return ss.str();
  }

  // get name for nd vector
  AxisKind axisKind = utils::getOutlinedAxisKind(brcIdx, rank);
  rank = std::min(static_cast<int64_t>(this->inferOpLibraryMaxRank(op)), rank);

  AlignKind alignKind = deduceAlignmentForMemRefType(dstVecType);
  assert(isOpsAligned.has_value());
  if (*isOpsAligned && axisKind != AxisKind::LAST)
    alignKind = AlignKind::ALIGN;

  ss << "_" << axisKindMap[axisKind] << "_axis_" << alignKindMap[alignKind]
     << "_" << rank << "d_" << getTypeName(op->getLoc(), elemType);
  return ss.str();
}

// //===----------------------------------------------------------------------===//
// // VDeinterleaveOp
// //===----------------------------------------------------------------------===//

template <>
int InferMaxRankExternalModel<VDeinterleaveOp>::inferOpLibraryMaxRank(
    Operation *op) const {
  auto concreteOp = cast<VDeinterleaveOp>(op);
  const int maxDeInterLeaveChannelNum = 2;
  if (concreteOp.getDeInterLeaveChannelNum() > maxDeInterLeaveChannelNum &&
      concreteOp.getIndexMode() == hivm::DeinterleaveMode::CHANNEL_0) {
    // select channel0 from N channels support 2d
    return 2;
  }
  // select channel from 2 channels only support 1d
  return 1;
}

template <>
std::string InferMaxRankExternalModel<VDeinterleaveOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<VDeinterleaveOp>(op);
  auto mode = concreteOp.getIndexMode();
  assert(mode != DeinterleaveMode::ALL_CHANNELS &&
         "There shouldn't exist double mode deinterleave library call"
         "which has been decomposed.");

  assert(mode <= DeinterleaveMode::CHANNEL_1 &&
         "deinterleave mode don't support select this channel");

  StringRef baseName = concreteOp.getOpName();
  ShapedType srcVecType = cast<ShapedType>(concreteOp.getSrc().getType());
  Type elemType = srcVecType.getElementType();

  std::string modeName = stringifyDeinterleaveMode(mode).lower();

  MemRefType srcMemRefType = cast<MemRefType>(concreteOp.getSrc().getType());
  int maxRank = inferOpLibraryMaxRank(concreteOp.getOperation());
  int rank = srcMemRefType.getRank();
  rank = rank <= maxRank ? rank : maxRank;

  std::stringstream ss;
  const int maxDeInterLeaveChannelNum = 2;
  if (concreteOp.getDeInterLeaveChannelNum() > maxDeInterLeaveChannelNum) {
    assert(
        mode == DeinterleaveMode::CHANNEL_0 &&
        "deinterleave mode only support select channel0 when channel num > 2");
    ss << baseName.data() << "_" << modeName
       << "_from_"
          "n_channels_"
       << rank << "d_" << getTypeName(concreteOp.getLoc(), elemType);
    return ss.str();
  }

  ss << baseName.data() << "_" << modeName << "_from_"
     << concreteOp.getDeInterLeaveChannelNum() << "_channels"
     << "_1d_" << getTypeName(concreteOp.getLoc(), elemType);
  return ss.str();
}

//===----------------------------------------------------------------------===//
// FinishDebugOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<FinishDebugOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  return "_mlir_ciface_finish_debug" + callNameMangleSuffix(op);
}

//===----------------------------------------------------------------------===//
// FixpipeOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<FixpipeOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<FixpipeOp>(op);
  StringRef baseCallName = concreteOp.getOpName();
  // TODO, support 5HD, and other transform mode
  StringRef modeName = stringifyFixpipeDMAMode(concreteOp.getDmaMode());

  Type srcElemType = getElementTypeOrSelf(concreteOp.getSrcOperandType());
  Type dstElemType = getElementTypeOrSelf(concreteOp.getDstOperandType());
  int srcRank = concreteOp.getSrcOperandType().getRank();
  int dstRank = concreteOp.getDstOperandType().getRank();

  auto mod = op->getParentOfType<ModuleOp>();
  auto isRegBased = mod && hacc::utils::isRegBasedArch(mod);

  Type dstType = concreteOp.getDst().getType();
  std::string dstScopeName = "";
  std::string dualStr = "_";

  if (isRegBased) {
    if (auto memrefTy = dyn_cast<BaseMemRefType>(dstType)) {
      if (auto dstScope = dyn_cast_if_present<AddressSpaceAttr>(
              memrefTy.getMemorySpace())) {
        dstScopeName = kAddressSpace2LibraryName.at(dstScope.getAddressSpace());
      }
    }
    if (auto dualModeAttr = concreteOp.getDualDstModeAttr()) {
      if (dualModeAttr.getDualDstMode() != FixpipeDualDstMode::NO_DUAL)
        dualStr = "_dual_";
    }
  }

  std::stringstream ss;
  ss << baseCallName.data() << "_" << modeName.data() << dualStr
     << getTypeName(concreteOp.getLoc(), srcElemType) << "_to_"
     << getTypeName(concreteOp.getLoc(), dstElemType) << "_" << srcRank << "d"
     << "_to_" << dstRank << (isRegBased ? "d_" : "d") << dstScopeName;
  return ss.str();
}

//===----------------------------------------------------------------------===//
// InitDebugOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<InitDebugOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  return "_mlir_ciface_init_debug" + callNameMangleSuffix(op);
}

//===----------------------------------------------------------------------===//
// MatmulOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<MatmulOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  return getLibraryCallNameForGlobalMmadOps<MatmulOp>(cast<MatmulOp>(op));
}

//===----------------------------------------------------------------------===//
// MixGroupMatmulOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<MixGroupMatmulOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  return getLibraryCallNameForGlobalMixMatmulOps<MixGroupMatmulOp>(
      cast<MixGroupMatmulOp>(op));
}

//===----------------------------------------------------------------------===//
// MixMatmulOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<MixMatmulOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  return getLibraryCallNameForGlobalMixMatmulOps<MixMatmulOp>(
      cast<MixMatmulOp>(op));
}

//===----------------------------------------------------------------------===//
// MmadL1Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<MmadL1Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<MmadL1Op>(op);
  auto baseCallName = concreteOp.getOpName().str();
  auto srcTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType()));
  auto dstTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInits()[0].getType()));
  auto transposeA = concreteOp.getATranspose();
  auto transposeB = concreteOp.getBTranspose();
  auto enableHF32 = concreteOp.getEnable_HF32();
  auto enableI4 = concreteOp.getEnable_I4();
  std::string transName = "";
  if (transposeA.has_value()) {
    transName = transName + "_ta";
  }
  if (transposeB.has_value()) {
    transName = transName + "_tb";
  }
  if (enableHF32.has_value()) {
    transName = transName + "_hf32";
  }

  if (enableI4.has_value()) {
    assert(!transposeA.has_value() && "i4 mmad doesn't support transpose A");
    transName = transName + "_i4";
  }
  if (concreteOp.getPerChannelBias()) {
    // TODO: change biasTypeName for int4 case
    auto biasTypeName = getTypeName(
        concreteOp.getLoc(),
        getElementTypeOrSelf(concreteOp.getPerChannelBias().getType()));
    return baseCallName + "_with_" + biasTypeName + "_bias_" + srcTypeName +
           "_to_" + dstTypeName + transName;
  } else {
    return baseCallName + "_" + srcTypeName + "_to_" + dstTypeName + transName;
  }
}

//===----------------------------------------------------------------------===//
// BatchMmadL1Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<BatchMmadL1Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<BatchMmadL1Op>(op);
  auto baseCallName = concreteOp.getOpName().str();
  auto srcTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType()));
  auto dstTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInits()[0].getType()));
  std::string suffix;
  if (concreteOp.getATranspose().has_value())
    suffix += "_ta";
  if (concreteOp.getBTranspose().has_value())
    suffix += "_tb";
  if (concreteOp.getEnable_HF32().has_value())
    suffix += "_hf32";

  if (concreteOp.getPerChannelBias()) {
    auto biasTypeName = getTypeName(
        concreteOp.getLoc(),
        getElementTypeOrSelf(concreteOp.getPerChannelBias().getType()));
    return baseCallName + "_with_" + biasTypeName + "_bias_" + srcTypeName +
           "_to_" + dstTypeName + suffix;
  }
  return baseCallName + "_" + srcTypeName + "_to_" + dstTypeName + suffix;
}

// Symbol token of one packed MatmulMx dataformat enumerator, shared by the
// lhs and rhs symbol parts.  The tokens agree with the a_format/b_format
// tokens used by the template registrations in LocalMmadUtils.h: cases 1-4
// cover the legacy packed formats (A5 mmadmx), and the native enumerators
// FP8E4M3_T(2)/FP16_T(5)/BF16_T(6) cover the Ascend960 heterogeneous forms
// where the lhs token must equal the A element's template token.
static std::optional<std::string>
getMxFormatToken(std::optional<llvm::APInt> format) {
  if (!format)
    return std::nullopt;
  switch (format->getSExtValue()) {
  case 1:
    return "fp8_e5m2_t";
  case 2:
    return "fp8_e4m3_t";
  case 3:
    return "fp4x2_e2m1_t";
  case 4:
    return "fp4_hif4_t";
  case 5:
    return "fp16";
  case 6:
    return "bf16";
  default:
    llvm_unreachable("unsupported Dataformat");
  }
}

//===----------------------------------------------------------------------===//
// MmadMxL1Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<MmadMxL1Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> /*isOpsAligned*/) const {
  auto concreteOp = cast<MmadMxL1Op>(op);
  auto baseCallName = concreteOp.getOpName().str();
  auto elemAType = getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType());
  auto elemBType = getElementTypeOrSelf(concreteOp.getDpsInputs()[1].getType());

  auto srcTypeName = getTypeName(concreteOp.getLoc(), elemAType);
  auto bTypeName = getTypeName(concreteOp.getLoc(), elemBType);
  auto dstTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInits()[0].getType()));

  std::string finalName = baseCallName;
  if (concreteOp.getPerChannelBias()) {
    auto biasTypeName = getTypeName(
        concreteOp.getLoc(),
        getElementTypeOrSelf(concreteOp.getPerChannelBias().getType()));
    finalName += "_with_" + biasTypeName + "_bias";
  }
  auto i8Type = IntegerType::get(concreteOp.getContext(), 8);
  if (elemAType == i8Type && elemBType == i8Type)
    finalName += "_" + srcTypeName + "_to_" + dstTypeName;
  else
    finalName += "_" + srcTypeName + "_" + bTypeName + "_to_" + dstTypeName;
  if (concreteOp.getATranspose().has_value())
    finalName += "_ta";
  if (concreteOp.getBTranspose().has_value())
    finalName += "_tb";

  auto lhsFmt = concreteOp.getLhsFormat();
  auto rhsFmt = concreteOp.getRhsFormat();
  std::optional<std::string> lhsFmtStr = getMxFormatToken(lhsFmt);
  std::optional<std::string> rhsFmtStr = getMxFormatToken(rhsFmt);

  if (!lhsFmtStr || !rhsFmtStr)
    return finalName;
  auto moduleOp = op->getParentOfType<ModuleOp>();
  bool isAscend960 = moduleOp && hacc::utils::isAscend960(moduleOp);
  bool isLegacyPackedFormat = elemAType == i8Type && elemBType == i8Type;
  bool isHeterogeneousFormat =
      isAscend960 && ((elemAType == i8Type) != (elemBType == i8Type));
  if (!isLegacyPackedFormat && !isHeterogeneousFormat)
    return finalName;
  return finalName + "_lhs_format_" + *lhsFmtStr + "_rhs_format_" + *rhsFmtStr;
}

//===----------------------------------------------------------------------===//
// Conv1DL1Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<Conv1DL1Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<Conv1DL1Op>(op);
  auto baseCallName = std::string("conv2d_group");

  auto srcTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType()));
  auto dstTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInits()[0].getType()));
  return baseCallName + "_" + srcTypeName + "_to_" + dstTypeName;
}

//===----------------------------------------------------------------------===//
// Conv2DL1Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<Conv2DL1Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<Conv2DL1Op>(op);
  auto baseCallName = std::string("conv2d_group");

  auto srcTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType()));
  auto dstTypeName =
      getTypeName(concreteOp.getLoc(),
                  getElementTypeOrSelf(concreteOp.getDpsInits()[0].getType()));
  return baseCallName + "_" + srcTypeName + "_to_" + dstTypeName;
}

//===----------------------------------------------------------------------===//
// LoadMXScaleOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<LoadMXScaleOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> /*isOpsAligned*/) const {
  auto concreteOp = cast<LoadMXScaleOp>(op);
  auto srcMemref = cast<MemRefType>(concreteOp.getSrcOperandType());
  assert(srcMemref.getMemorySpace() &&
         "LoadMXScaleOp source must have a memory space");
  std::string fnName = getLibraryCallNameForCopyLikeOp(
      concreteOp.getOpName().str(), concreteOp.getSrc().getType(),
      concreteOp.getDst().getType(), concreteOp.getLoc(), srcMemref.getRank());
  if (isPreAllocationEnabled(concreteOp))
    fnName += "_prealloc";
  return fnName;
}

//===----------------------------------------------------------------------===//
// NCHW2NC1HWC0Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<NCHW2NC1HWC0Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> /*isOpsAligned*/) const {
  auto concreteOp = cast<NCHW2NC1HWC0Op>(op);
  Type elemType = getElementTypeOrSelf(concreteOp.getSrc().getType());
  std::string fnName = concreteOp.getOpName().str() + "_" +
                       getTypeName(concreteOp.getLoc(), elemType);
  if (isPreAllocationEnabled(concreteOp))
    fnName += "_prealloc";
  return fnName;
}

//===----------------------------------------------------------------------===//
// NCHW2C1HWNC0Op
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<NCHW2C1HWNC0Op>::getOpLibraryCallName(
    Operation *op, std::optional<bool> /*isOpsAligned*/) const {
  auto concreteOp = cast<NCHW2C1HWNC0Op>(op);
  Type elemType = getElementTypeOrSelf(concreteOp.getSrc().getType());
  std::string fnName = concreteOp.getOpName().str() + "_" +
                       getTypeName(concreteOp.getLoc(), elemType);
  if (isPreAllocationEnabled(concreteOp))
    fnName += "_prealloc";
  return fnName;
}

//===----------------------------------------------------------------------===//
// ND2NZOp
//===----------------------------------------------------------------------===//

template <>
std::string NoMaxRankExternalModel<ND2NZOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<ND2NZOp>(op);
  std::string callName = concreteOp.getOpName().str();
  for (Operation *nextOp : concreteOp.getDst().getUsers()) {
    if (auto mmadl1Op = llvm::dyn_cast<hivm::MmadL1Op>(nextOp)) {
      if (mmadl1Op.getPerChannelBias() == concreteOp.getDst())
        callName = callName + "_forbias";
    }
    if (auto mmadMxOp = llvm::dyn_cast<hivm::MmadMxL1Op>(nextOp)) {
      if (mmadMxOp.getPerChannelBias() == concreteOp.getDst())
        callName = callName + "_forbias";
    }
  }
  // A rank-3 source carries a leading batch dimension. Append _batch only
  // when that batched symbol is Native for this type and these scopes.
  auto srcValue = concreteOp.getDpsInputs()[0];
  auto srcType = dyn_cast<MemRefType>(srcValue.getType());
  if (srcType && srcType.getRank() == 3 &&
      isNativeNd2NzBatch(
          op, srcType.getElementType(),
          cubeLoadSpaceOr(srcType, AddressSpace::GM),
          cubeLoadSpaceOr(concreteOp.getDst().getType(), AddressSpace::L1)))
    callName = callName + "_batch";

  Type eleType = getElementTypeOrSelf(concreteOp.getDpsInputs()[0].getType());
  auto elemTypeName = getTypeName(concreteOp.getLoc(), eleType);
  std::string fnName = callName + "_" + elemTypeName;
  if (isPreAllocationEnabled(concreteOp))
    fnName += "_prealloc";
  return fnName;
}

// //===----------------------------------------------------------------------===//
// // VReduceOp
// //===----------------------------------------------------------------------===//

template <>
std::string InferMaxRankExternalModel<VReduceOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  bool enableVCG = false;
  auto concreteOp = cast<VReduceOp>(op);
  if (concreteOp->getParentOfType<func::FuncOp>()->hasAttr(
          hivm::EnableSavingUbAttr::name)) {
    enableVCG = true;
  }
  StringRef baseName = concreteOp.getOpName();
  MemRefType srcVecType = cast<MemRefType>(concreteOp.getSrc().getType());
  int rank = srcVecType.getRank();
  llvm::ArrayRef<int64_t> reduceDims = concreteOp.getReduceDims();
  assert(reduceDims.size() == 1 &&
         "reduce dimensions array is not decomposed yet");

  bool firstAxis = reduceDims[0] == 0;
  bool lastAxis = reduceDims[0] == rank - 1;
  bool midAxis = !firstAxis && !lastAxis;
  auto reduceOpName =
      stringifyReduceOperation(concreteOp.getArith().getReduceOp());
  // With-index reduce ops only have 2D library registrations
  // (_r_, _ra_, _ar_ with index). 3D-only templates (_ra0a1_, _ara_, _aar_)
  // do not register with-index variants, so we must skip them here.
  bool isWithIndex =
      VReduceOp::isWithIndex(concreteOp.getArith().getReduceOp());
  // Cap rank to 2 so 3D-only paths are unreachable.
  if (isWithIndex && rank > 2) {
    rank = 2;
  }
  std::stringstream ss;
  if (concreteOp.useVectorCrossIntr(lastAxis, rank)) {
    ss << (enableVCG ? "enablevcg_" : "enablevc_");
  }
  ss << baseName.data() << "_" << reduceOpName.str();
  if (concreteOp.getIndices()) {
    ss << "_with_specified_index";
  }
  const int dim3Rank = 3;
  const int maxLastDim = 2;
  if (rank == 1) {
    ss << "_r_";
  } else if (!isWithIndex && ((firstAxis && rank >= dim3Rank) ||
                              (midAxis && (reduceDims[0] <= rank - 3)))) {
    ss << "_ra0a1_";
    rank = dim3Rank;
  } else if (!isWithIndex && midAxis && (reduceDims[0] > rank - 3)) {
    ss << "_ara_";
    rank = dim3Rank;
  } else if (firstAxis) {
    ss << "_ra_";
  } else if (!isWithIndex && lastAxis && rank >= dim3Rank) {
    ss << "_aar_";
    rank = dim3Rank;
  } else if (midAxis) {
    ss << "_ra_";
  } else if (lastAxis) {
    ss << "_ar_";
    rank = std::min(rank, maxLastDim);
  }

  Type eleType = srcVecType.getElementType();
  ss << getTypeName(concreteOp.getLoc(), eleType);
  return ss.str();
}

template <>
int InferMaxRankExternalModel<VReduceOp>::inferOpLibraryMaxRank(
    Operation *op) const {
  auto concreteOp = cast<VReduceOp>(op);
  llvm::ArrayRef<int64_t> reduceDims = concreteOp.getReduceDims();
  assert(!reduceDims.empty() && "reduce dimensions array must not be empty.");
  assert(reduceDims.size() == 1 &&
         "reduce dimensions array is not decomposed yet.");
  int reduceIdx = reduceDims[0];
  MemRefType srcVecType = cast<MemRefType>(concreteOp.getSrc().getType());
  int rank = srcVecType.getRank();
  assert(rank > 0 && "invalid MemRefType rank");
  // R: 1d
  if (rank == 1) {
    return 1;
  }
  bool firstAxis = (reduceIdx == 0);
  bool lastAxis = (reduceIdx == rank - 1);
  // RA0A1: 3d
  if (firstAxis && rank >= 3) {
    return 3;
  }
  // RA: 2d; AR: 2d
  if (firstAxis || lastAxis) {
    return 2;
  }
  llvm::report_fatal_error("no support for middle axis reduction");
}

//===----------------------------------------------------------------------===//
// VTransposeOp
//===----------------------------------------------------------------------===//

template <>
int InferMaxRankExternalModel<VTransposeOp>::inferOpLibraryMaxRank(
    Operation *op) const {
  auto concreteOp = cast<VTransposeOp>(op);
  const int maxRank = 3;
  ArrayRef<int64_t> permutation = concreteOp.getPermutation();
  SmallVector<int64_t> transposeAxes =
      hivm::util::getTransposeAxes(permutation);
  return hivm::util::isTransposeWithLastAxis(permutation)
             ? (hivm::util::isTransposeAdjacentAxes(transposeAxes) ? maxRank - 1
                                                                   : maxRank)
             : maxRank;
}

template <>
std::string InferMaxRankExternalModel<VTransposeOp>::getOpLibraryCallName(
    Operation *op, std::optional<bool> isOpsAligned) const {
  auto concreteOp = cast<VTransposeOp>(op);
  ArrayRef<int64_t> permutation = concreteOp.getPermutation();
  const bool isWithLastAxis = isTransposeWithLastAxis(permutation);

  // Currently support three kinds of libs.
  // - transpose 2d lib for last axis transpose, (x, y) to (y, x);
  // - transpose 3d lib for last axis transpose, (x, y, z) to (z, y, x).
  // - transpose 3d lib for non-last axis transpose, (x, y, z) to (y, x, z).
  int dim = this->inferOpLibraryMaxRank(op);
  std::string desc = isWithLastAxis ? "with_last_axis" : "without_last_axis";

  StringRef baseName = concreteOp.getOpName();
  MemRefType srcMemrefType = cast<MemRefType>(concreteOp.getSrc().getType());
  auto elemTypeName =
      getTypeName(concreteOp.getLoc(), srcMemrefType.getElementType());

  std::stringstream ss;
  ss << baseName.data() << "_" << this->getOpLibraryCallRank(op, dim) << "d"
     << "_" << desc << "_" << elemTypeName;
  return ss.str();
}

//===----------------------------------------------------------------------===//
// CustomOp / CustomMacroOp
//===----------------------------------------------------------------------===//

namespace {
template <typename CustomOpT>
static std::string getHistogramLibraryCallName(CustomOpT op) {
  ShapedType srcTy = cast<ShapedType>(op.getInputs()[0].getType());
  Type elemType = srcTy.getElementType();
  std::stringstream ss;
  ss << "histogram";
  if (srcTy.getRank() == 1)
    ss << "_1d";
  if (op.getInputs().size() > 2)
    ss << "_masked";
  ss << "_" << getTypeName(op->getLoc(), elemType);
  // Select the small-bin entry before template linking. Dynamic bin counts,
  // masked inputs and other element types retain the general implementation.
  auto mod = op->template getParentOfType<ModuleOp>();
  if (mod && hacc::utils::isRegBasedArch(mod) && srcTy.getRank() == 1 &&
      elemType.isInteger(32) && op.getInputs().size() == 2) {
    if (auto constant =
            op.getInputs()[1].template getDefiningOp<arith::ConstantOp>()) {
      if (auto bins = dyn_cast<IntegerAttr>(constant.getValue())) {
        if (bins.getInt() > 0 && bins.getInt() <= 256)
          ss << "_small_bins";
      }
    }
  }
  return ss.str();
}

template <typename CustomOpT>
static std::string getGatherLoadLibraryCallName(CustomOpT op) {
  const auto srcType = op->getOperand(0).getType();
  const std::string srcTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(srcType));

  const auto idxType = cast<ShapedType>(op->getOperand(1).getType());
  const auto rank = idxType.getRank();
  const std::string libCallDim = std::to_string(rank) + "d";
  const std::string idxTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(idxType));

  return "gather_out_to_ub_" + libCallDim + "_" + srcTypeStr + "_" + idxTypeStr;
}

template <typename CustomOpT>
static std::string getIndexSelectLibraryCallName(CustomOpT op) {
  auto idxType = cast<ShapedType>(op->getOperand(1).getType());
  int idxRank = idxType.getRank();
  const std::string idxDim = std::to_string(idxRank) + "d";

  auto extraAttr = op.getExtraAttr();
  auto srcRank = extraAttr.getValue().str();
  const std::string srcDim = srcRank.substr(srcRank.length() - 1, 1) + "d";

  Type srcType = op->getOperand(0).getType();
  const std::string srcTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(srcType));
  const std::string idxTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(idxType));
  return "index_select_" + srcDim + "_" + srcTypeStr + "_" + idxDim + "_" +
         idxTypeStr;
}

// Keyed on the gathered tensor's element type and the region metadata's
// element type, matching REGISTER_SPARSE_GATHER_LOAD_TO_L1BUFFER in
// RegBase/Cube/include/DMA/SparseGatherNd2nz.h.
template <typename CustomOpT>
static std::string getSparseGatherLoadToL1BufferLibraryCallName(CustomOpT op) {
  const std::string baseTypeStr = getTypeName(
      op->getLoc(), getElementTypeOrSelf(op->getOperand(0).getType()));
  const std::string idxTypeStr = getTypeName(
      op->getLoc(), getElementTypeOrSelf(op->getOperand(1).getType()));
  return "sparse_gather_load_to_L1buffer_" + baseTypeStr + "_" + idxTypeStr;
}

template <typename CustomOpT>
static std::string getIndirectAtomicLibraryCallName(CustomOpT op) {
  std::string opName = "unknown";
  bool isBlockScope = false;
  if (auto extraAttr = op.getExtraAttr()) {
    SmallVector<StringRef> entries;
    extraAttr.getValue().split(entries, ',');
    for (StringRef entry : entries) {
      StringRef key;
      StringRef value;
      std::tie(key, value) = entry.split('=');
      key = key.trim();
      value = value.trim();
      if (key == "operate" && !value.empty()) {
        opName = value.str();
      } else if (key == "scope") {
        isBlockScope = value == "cta";
      }
    }
  }

  ValueRange inputs = op.getInputs();
  const bool hasMask = inputs.size() > 3;

  Type valueType = inputs[2].getType();
  const std::string valueTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(valueType));

  Type offsetsType = inputs[1].getType();
  const std::string offsetsTypeStr =
      getTypeName(op->getLoc(), getElementTypeOrSelf(offsetsType));

  const bool isSoftwareAcceleratedOp =
      opName == "or" || opName == "and" || opName == "xor";
  std::string scopePrefix = "";
  if (isSoftwareAcceleratedOp)
    scopePrefix = isBlockScope ? "block_" : "soft_";

  return "indirect_atomic_" + scopePrefix + opName +
         (hasMask ? "" : "_no_mask") + "_" + valueTypeStr + "_" +
         offsetsTypeStr;
}

template <typename CustomOpT>
std::string customOpLibraryCallName(Operation *op,
                                    std::optional<bool> isOpsAligned) {
  auto concreteOp = cast<CustomOpT>(op);

  if (concreteOp.isBuiltin()) {
    if (concreteOp.getName() == CustomOpT::kBuiltinGatherLoadName)
      return getGatherLoadLibraryCallName(concreteOp);
    if (concreteOp.getName() == CustomOpT::kBuiltinIndexSelectName)
      return getIndexSelectLibraryCallName(concreteOp);
    if (concreteOp.getName() == CustomOpT::kBuiltinIndirectAtomicName)
      return getIndirectAtomicLibraryCallName(concreteOp);
    // The kBuiltinOnlineSoftmaxNZName handles 3 functions.
    if (concreteOp.getName() == CustomOpT::kBuiltinOnlineSoftmaxNZName) {
      // The forward function + causal + runtime checking
      if (concreteOp.getInputs().size() == 5)
        return "online_softmax_nz_f16_f8e4m3fn_causal_if";

      // The forward function + causal
      if (concreteOp.getInputs().size() == 4)
        return "online_softmax_nz_f16_f8e4m3fn_causal";

      // The normal forward function
      return "online_softmax_nz_f16_f8e4m3fn";
    }
    if (concreteOp.getName() == CustomOpT::kBuiltinHistogramName)
      return getHistogramLibraryCallName(concreteOp);
    if (concreteOp.getName() ==
        CustomOpT::kBuiltinSparseGatherLoadToL1BufferName)
      return getSparseGatherLoadToL1BufferLibraryCallName(concreteOp);
    if (concreteOp.getName() == CustomOpT::kBuiltinProtonGetSysCntName)
      return "proton_get_sys_cnt";
    if (concreteOp.getName() == CustomOpT::kBuiltinProtonCircularStoreName)
      return "proton_circular_store";
    if (concreteOp.getName() == CustomOpT::kBuiltinProtonScopeBoundaryName)
      return "proton_scope_boundary";
    if (concreteOp.getName() == CustomOpT::kBuiltinProtonGetSysCntCubeName)
      return "proton_get_sys_cnt_cube";
    if (concreteOp.getName() == CustomOpT::kBuiltinProtonCircularStoreCubeName)
      return "proton_circular_store_cube";
    llvm::report_fatal_error("Unsupported builtin CustomOp");
  }

  // add _mlir_ciface_ prefix if no memref in op's operands and values
  auto hasMemrefInArgOrRet = [&concreteOp]() {
    auto isMemref = [](Value v) {
      return ::llvm::isa<::mlir::BaseMemRefType>(v.getType());
    };
    if (::llvm::any_of(concreteOp->getOperands(), isMemref))
      return true;
    if (::llvm::any_of(concreteOp.getResults(), isMemref))
      return true;
    return false;
  };
  std::string prefix = concreteOp.getSymbol();
  if (!hasMemrefInArgOrRet()) {
    prefix = "_mlir_ciface_" + prefix;
  }
  if constexpr (std::is_same_v<CustomOpT, hivm::CustomOp>) {
    // User CustomOps name their implementation directly. Distributed ops keep
    // the MIX core suffix used by their runtime entry points.
    if (!isDistributedTypeCustomOp(op))
      return prefix;
  }
  return prefix + callNameMangleSuffix(op);
}
} // namespace

#define DEFINE_CUSTOM_OP_INFER_MAX_RANK(OP)                                    \
  template <>                                                                  \
  int InferMaxRankExternalModel<OP>::inferOpLibraryMaxRank(Operation *op)      \
      const {                                                                  \
    return cast<OP>(op).getMaxRank();                                          \
  }                                                                            \
  template <>                                                                  \
  std::string InferMaxRankExternalModel<OP>::getOpLibraryCallName(             \
      Operation *op, std::optional<bool> isOpsAligned) const {                 \
    return customOpLibraryCallName<OP>(op, isOpsAligned);                      \
  }

DEFINE_CUSTOM_OP_INFER_MAX_RANK(CustomOp)
DEFINE_CUSTOM_OP_INFER_MAX_RANK(CustomMacroOp)

#undef DEFINE_CUSTOM_OP_INFER_MAX_RANK

#define REGISTER_STATIC_MAX_RANK(OP, MAX_RANK)                                 \
  OP::attachInterface<StaticMaxRankExternalModel<OP, /*MaxRank=*/MAX_RANK>>(   \
      *ctx)

#define REGISTER_INFER_MAX_RANK(OP)                                            \
  OP::attachInterface<InferMaxRankExternalModel<OP>>(*ctx)

#define REGISTER_NO_MAX_RANK(OP)                                               \
  OP::attachInterface<NoMaxRankExternalModel<OP>>(*ctx)

#define REGISTER_NO_LIBRARY_FUNCTION(OP)                                       \
  OP::attachInterface<NoLibCallExternalModel<OP>>(*ctx)

void bishengir::hivm::detail::registerLibraryFunctionOpInterfaceExtension(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, HIVMDialect *dialect) {
    // Vector ops
    REGISTER_INFER_MAX_RANK(VBrcOp);
    REGISTER_INFER_MAX_RANK(VReduceOp);
    REGISTER_INFER_MAX_RANK(VDeinterleaveOp);
    REGISTER_INFER_MAX_RANK(VTransposeOp);

    REGISTER_INFER_MAX_RANK(CustomOp);
    REGISTER_INFER_MAX_RANK(CustomMacroOp);

    REGISTER_STATIC_MAX_RANK(VExpOp, 3);
    REGISTER_STATIC_MAX_RANK(VAbsOp, 3);
    REGISTER_STATIC_MAX_RANK(VLnOp, 3);
    REGISTER_STATIC_MAX_RANK(VReluOp, 3);
    REGISTER_STATIC_MAX_RANK(VRsqrtOp, 3);
    REGISTER_STATIC_MAX_RANK(VSqrtOp, 3);
    REGISTER_STATIC_MAX_RANK(VRecOp, 3);
    REGISTER_STATIC_MAX_RANK(VNotOp, 3);
    REGISTER_STATIC_MAX_RANK(VAddOp, 3);
    REGISTER_STATIC_MAX_RANK(VMulOp, 3);
    REGISTER_STATIC_MAX_RANK(VMulExtOp, 3);
    REGISTER_STATIC_MAX_RANK(VMaxOp, 3);
    REGISTER_STATIC_MAX_RANK(VMinOp, 3);
    REGISTER_STATIC_MAX_RANK(VOrOp, 3);
    REGISTER_STATIC_MAX_RANK(VAndOp, 3);
    REGISTER_STATIC_MAX_RANK(VXorOp, 2);
    REGISTER_STATIC_MAX_RANK(VShLOp, 3);
    REGISTER_STATIC_MAX_RANK(VShROp, 3);
    REGISTER_STATIC_MAX_RANK(VPowOp, 1);
    REGISTER_STATIC_MAX_RANK(VSubOp, 3);
    REGISTER_STATIC_MAX_RANK(VDivOp, 3);
    REGISTER_STATIC_MAX_RANK(VArangeOp, 3);
    REGISTER_STATIC_MAX_RANK(VInterleaveOp, 1);
    REGISTER_STATIC_MAX_RANK(VFlipOp, 1);
    REGISTER_STATIC_MAX_RANK(VMulextendedOp, 1);
    REGISTER_INFER_MAX_RANK(VGatherOp);
    REGISTER_STATIC_MAX_RANK(VGatherMaskOp, 1);
    REGISTER_STATIC_MAX_RANK(VCumprodOp, 1);
    REGISTER_STATIC_MAX_RANK(VCumsumOp, 2);
    REGISTER_STATIC_MAX_RANK(VCummaxOp, 2);
    REGISTER_STATIC_MAX_RANK(VCumminOp, 2);
    REGISTER_STATIC_MAX_RANK(VSortOp, 1);
    REGISTER_STATIC_MAX_RANK(VCmpOp, 1);
    REGISTER_STATIC_MAX_RANK(VCastOp, 2);
    REGISTER_STATIC_MAX_RANK(VSelOp, 1);
    REGISTER_NO_LIBRARY_FUNCTION(VTanhOp);
    REGISTER_NO_LIBRARY_FUNCTION(VSinOp);
    REGISTER_NO_LIBRARY_FUNCTION(VCosOp);
    REGISTER_NO_LIBRARY_FUNCTION(VErfOp);
    REGISTER_NO_LIBRARY_FUNCTION(VModOp);
    REGISTER_NO_LIBRARY_FUNCTION(VPadOp);
    REGISTER_NO_LIBRARY_FUNCTION(VConcatOp);

    // Dma Ops
    REGISTER_INFER_MAX_RANK(LoadOp);
    REGISTER_STATIC_MAX_RANK(StoreOp, 3);
    REGISTER_STATIC_MAX_RANK(IndirectStoreOp, 5);
    REGISTER_STATIC_MAX_RANK(CopyOp, 3);
    REGISTER_STATIC_MAX_RANK(NZ2NDOp, 2);
    REGISTER_STATIC_MAX_RANK(L12UBOp, 2);
    REGISTER_NO_MAX_RANK(FixpipeOp);
    REGISTER_NO_MAX_RANK(ND2NZOp);
    REGISTER_NO_MAX_RANK(LoadMXScaleOp);
    REGISTER_NO_MAX_RANK(NCHW2NC1HWC0Op);
    REGISTER_NO_MAX_RANK(NCHW2C1HWNC0Op);
    REGISTER_NO_LIBRARY_FUNCTION(AtomicCasOp);
    REGISTER_NO_LIBRARY_FUNCTION(AtomicXchgOp);
    REGISTER_NO_LIBRARY_FUNCTION(AtomicRMWOp);

    // Macro Ops
    REGISTER_NO_MAX_RANK(MmadL1Op);
    REGISTER_NO_MAX_RANK(MmadMxL1Op);
    REGISTER_NO_MAX_RANK(Conv1DL1Op);
    REGISTER_NO_MAX_RANK(Conv2DL1Op);
    REGISTER_NO_MAX_RANK(MatmulOp);
    REGISTER_NO_MAX_RANK(MixMatmulOp);
    REGISTER_NO_MAX_RANK(MixGroupMatmulOp);
    REGISTER_NO_MAX_RANK(BatchMmadL1Op);

    // Other ops
    REGISTER_STATIC_MAX_RANK(DebugOp, 8);
    REGISTER_NO_MAX_RANK(FinishDebugOp);
    REGISTER_NO_MAX_RANK(InitDebugOp);
    REGISTER_STATIC_MAX_RANK(EmbeddingGatherOp, 3);
    REGISTER_STATIC_MAX_RANK(GatherTOp, 5);
    REGISTER_STATIC_MAX_RANK(IndexPutOp, 5);
    REGISTER_STATIC_MAX_RANK(ScatterTOp, 5);
    REGISTER_STATIC_MAX_RANK(IndirectLoadOp, 5);
    REGISTER_STATIC_MAX_RANK(StrideLoadOp, 3);
    REGISTER_STATIC_MAX_RANK(StrideStoreOp, 3);
  });
}

#undef REGISTER_VECTOR_STATIC_MAX_RANK
