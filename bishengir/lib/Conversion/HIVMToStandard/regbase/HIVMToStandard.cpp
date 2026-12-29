//===- HIVMToStandard.cpp - conversion from HIVM to Standard dialect ------===//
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
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/HIVMToStandard/HIVMToStandard.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include <cassert>
#include <cstddef>
#include <set>
#include <string>
#include <type_traits>
#include <utility>

using namespace mlir;
using namespace mlir::hivm;

namespace {

static const DenseMap<std::pair<AddressSpace, AddressSpace>,
                      std::pair<bool, bool>>
    kSrcDstNeedPading{
        {std::make_pair(AddressSpace::UB, AddressSpace::UB),
         std::pair{false, false}},
        {std::make_pair(AddressSpace::UB, AddressSpace::L1),
         std::pair{false, false}},
        {std::make_pair(AddressSpace::GM, AddressSpace::L1),
         std::pair{true, false}}, // V2
        {std::make_pair(AddressSpace::UB, AddressSpace::GM),
         std::pair{false, false}}, // V2
        {std::make_pair(AddressSpace::GM, AddressSpace::UB),
         std::pair{true, true}}, // DMA OUT TO UB
    };

static const DenseMap<hivm::EvictionPolicy, uint32_t> EvictionPolicyMap{
    {hivm::EvictionPolicy::EvictFirst, 0},
    {hivm::EvictionPolicy::EvictLast, 1},
};

static MemRefType makeStridedLayoutAndShapeDynamic(MemRefType type) {
  return MemRefType::Builder(type)
      .setLayout(StridedLayoutAttr::get(
          type.getContext(), ShapedType::kDynamic,
          SmallVector<int64_t>(type.getRank(), ShapedType::kDynamic)))
      .setShape(SmallVector<int64_t>(type.getRank(), ShapedType::kDynamic));
}

static SmallVector<Type, 4>
extractOperandTypes(const SmallVectorImpl<Value> &operands) {
  SmallVector<Type, 4> result;
  result.reserve(operands.size());
  for (const auto &operand : operands) {
    auto type = operand.getType();
    // The underlying descriptor type (e.g. LLVM) does not have layout
    // information. Canonicalizing the type at the level of std when going into
    // a library call avoids needing to introduce DialectCastOp.
    if (auto memrefType = dyn_cast<MemRefType>(type))
      result.push_back(makeStridedLayoutAndShapeDynamic(memrefType));
    else
      result.push_back(type);
  }
  return result;
}

//===----------------------------------------------------------------------===//
// This file contains code from the LLVM Project.
// Original License: Apache License v2.0 with LLVM Exceptions
// Original Copyright: NA
// Original Source:
// https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/LinalgToStandard/LinalgToStandard.cpp
//===----------------------------------------------------------------------===//

static SmallVector<Value, 4>
createTypeCanonicalizedMemRefOperands(OpBuilder &b, Location loc,
                                      ValueRange operands) {
  SmallVector<Value, 4> res;
  res.reserve(operands.size());
  for (auto op : operands) {
    auto memrefType = dyn_cast<MemRefType>(op.getType());
    if (!memrefType) {
      res.push_back(op);
      continue;
    }
    Value cast = b.create<memref::CastOp>(
        loc, makeStridedLayoutAndShapeDynamic(memrefType), op);
    res.push_back(cast);
  }
  return res;
}

static func::CallOp createLibCall(PatternRewriter &rewriter, Operation *op,
                                  ModuleOp mod, const std::string &libCallName,
                                  const SmallVector<Value> &inputOperands,
                                  TypeRange resultTypes) {
  Location loc = op->getLoc();
  MLIRContext *ctx = rewriter.getContext();

  FlatSymbolRefAttr fnNameAttr = SymbolRefAttr::get(ctx, libCallName);
  if (!mod.lookupSymbol(fnNameAttr.getAttr())) {
    auto libFnType = rewriter.getFunctionType(
        extractOperandTypes(inputOperands), resultTypes);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(mod.getBody(), std::prev(mod.getBody()->end()));

    func::FuncOp funcOp = rewriter.create<func::FuncOp>(
        mlir::FileLineColLoc::get(ctx, "internal", 0, 0), fnNameAttr.getValue(),
        libFnType);
    funcOp->setAttr(LLVM::LLVMDialect::getEmitCWrapperAttrName(),
                    UnitAttr::get(ctx));

    funcOp.setPrivate();

    // Determine the func core type of the lib call decl, based on either
    // special cases such as debug helper functions or the core
    // type of original op.
    std::optional<hivm::TFuncCoreType> funcCoreType;
    if (isa<hivm::PBarrierArriveOp, hivm::PBarrierWaitOp,
            hivm::PBarrierTryWaitOp>(op) ||
        llvm::StringRef(libCallName).starts_with("_mlir_ciface_init_debug") ||
        llvm::StringRef(libCallName).starts_with("_mlir_ciface_finish_debug") ||
        llvm::StringRef(libCallName).starts_with("proton_scope_boundary")) {
      funcCoreType = hivm::TFuncCoreType::AIC_OR_AIV;
    } else if (auto infer = dyn_cast<CoreTypeInterface>(op)) {
      auto coreTypeMaybe = infer.getCoreType();
      if (coreTypeMaybe) {
        switch (coreTypeMaybe.value()) {
        case hivm::TCoreType::CUBE:
          funcCoreType = hivm::TFuncCoreType::AIC;
          break;
        case hivm::TCoreType::VECTOR:
          funcCoreType = hivm::TFuncCoreType::AIV;
          break;
        case hivm::TCoreType::CUBE_OR_VECTOR:
        case hivm::TCoreType::CUBE_AND_VECTOR:
          llvm::report_fatal_error(
              "standard library call shouldn't have mix core type!");
          break;
        }
      }
    }

    if (funcCoreType)
      funcOp->setAttr(
          mlir::hivm::TFuncCoreTypeAttr::name,
          hivm::TFuncCoreTypeAttr::get(op->getContext(), *funcCoreType));

    // Only mark AIV lib calls as noinline by default; other lib calls are
    // always inlined. Custom ops use their explicit or builtin inline policy,
    // falling back to noinline.
    bool markNoInline = hivm::detail::getMarkLibCallNoInline() &&
                        funcCoreType == hivm::TFuncCoreType::AIV;
    std::optional<hivm::InlineMode> inlineMode;
    if (auto customOp = dyn_cast<hivm::CustomOp>(op)) {
      auto builtin = hivm::CustomOp::kBuiltins.find(customOp.getName());
      auto defaultMode = hivm::InlineMode::NoInline;
      if (builtin != hivm::CustomOp::kBuiltins.end())
        defaultMode = builtin->second.inlineMode.value_or(defaultMode);
      inlineMode = customOp.getInlineMode().value_or(defaultMode);
    } else if (auto customMacroOp = dyn_cast<hivm::CustomMacroOp>(op))
      inlineMode =
          customMacroOp.getInlineMode().value_or(hivm::InlineMode::NoInline);
    if (inlineMode) {
      switch (*inlineMode) {
      case hivm::InlineMode::AlwaysInline:
        markNoInline = false;
        break;
      case hivm::InlineMode::NoInline:
        markNoInline = true;
        break;
      }
    }

    // Final override: mssanitizer/msprof need device lib calls inlined even
    // when the policy above says otherwise.
    if (hivm::detail::getForceInlineLibCalls())
      markNoInline = false;

    auto haccInlineAttr = hacc::stringifyHACCToLLVMIRTranslateAttr(
        markNoInline ? hacc::HACCToLLVMIRTranslateAttr::NOINLINE
                     : hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE);
    funcOp->setAttr(haccInlineAttr, rewriter.getUnitAttr());

    if (markNoInline)
      funcOp->setAttr(
          hacc::HACCFuncTypeAttr::name,
          hacc::HACCFuncTypeAttr::get(ctx, hacc::HACCFuncType::DEVICE));
  }

  return rewriter.create<func::CallOp>(
      loc, fnNameAttr.getValue(), resultTypes,
      createTypeCanonicalizedMemRefOperands(rewriter, loc, inputOperands));
}

template <typename OpType>
static void replaceWithLibCall(PatternRewriter &rewriter, OpType op,
                               const std::string &libCallName,
                               const SmallVector<Value> &inputOperands,
                               TypeRange resultTypes) {
  ModuleOp mod = op->template getParentOfType<ModuleOp>();
  func::CallOp call =
      createLibCall(rewriter, op, mod, libCallName, inputOperands, resultTypes);

  // Preserve the declared VF requirements of separately compiled objects.
  if (op->hasAttr("device_object")) {
    if (auto mode = op->getAttr(hivm::VFModeAttr::name))
      call->setAttr(hivm::kImportVFModeAttrName, mode);
  }
  rewriter.replaceOp(op, call);
}
static Type inferRankReducedResultType(ArrayRef<int64_t> resultShape,
                                       MemRefType sourceRankedTensorType,
                                       ArrayRef<int64_t> offsets,
                                       ArrayRef<int64_t> sizes,
                                       ArrayRef<int64_t> strides,
                                       const std::set<int> &dims) {
  auto inferredType = llvm::cast<MemRefType>(memref::SubViewOp::inferResultType(
      sourceRankedTensorType, offsets, sizes, strides));
  assert(inferredType.getRank() >= static_cast<int64_t>(resultShape.size()) &&
         "expected ");
  if (inferredType.getRank() == static_cast<int64_t>(resultShape.size()))
    return inferredType;

  // Compute the layout and result type.
  auto inferredLayout = llvm::cast<StridedLayoutAttr>(inferredType.getLayout());
  SmallVector<int64_t> rankReducedStrides;
  rankReducedStrides.reserve(resultShape.size());
  for (auto [idx, value] : llvm::enumerate(inferredLayout.getStrides())) {
    if (dims.find(idx) == dims.end())
      rankReducedStrides.push_back(value);
  }
  return MemRefType::get(resultShape, inferredType.getElementType(),
                         StridedLayoutAttr::get(inferredLayout.getContext(),
                                                inferredLayout.getOffset(),
                                                rankReducedStrides),
                         inferredType.getMemorySpace());
}

static Type inferRankReducedResultType(ArrayRef<int64_t> resultShape,
                                       MemRefType sourceRankedTensorType,
                                       ArrayRef<OpFoldResult> offsets,
                                       ArrayRef<OpFoldResult> sizes,
                                       ArrayRef<OpFoldResult> strides,
                                       const std::set<int> &dims) {
  SmallVector<int64_t> staticOffsets, staticSizes, staticStrides;
  SmallVector<Value> dynamicOffsets, dynamicSizes, dynamicStrides;
  dispatchIndexOpFoldResults(offsets, dynamicOffsets, staticOffsets);
  dispatchIndexOpFoldResults(sizes, dynamicSizes, staticSizes);
  dispatchIndexOpFoldResults(strides, dynamicStrides, staticStrides);
  return inferRankReducedResultType(resultShape, sourceRankedTensorType,
                                    staticOffsets, staticSizes, staticStrides,
                                    dims);
}

/// Using reducedAxes to specify arbitrary axis to create forOp.
/// \param reducedAxes reducedAxes to create forOp
/// \return SubView of memrefValsMaybe
static SmallVector<Value>
reduceMemrefsToNestedForUsingAxes(PatternRewriter &rewriter, Location loc,
                                  ValueRange memrefValsMaybe,
                                  std::set<int> reducedAxes) {
  Value memrefVal;
  for (auto val : memrefValsMaybe) {
    if (isa<MemRefType>(val.getType())) {
      memrefVal = val;
      break;
    }
  }
  if (!memrefVal) {
    // nothing needs to be reduced
    return memrefValsMaybe;
  }

  MemRefType vecType = cast<MemRefType>(memrefVal.getType());
  int64_t rank = vecType.getRank();

  for (auto val : memrefValsMaybe) {
    if (isa<MemRefType>(val.getType())) {
      if (dyn_cast<MemRefType>(val.getType()).getRank() != rank) {
        // do nothing for invalid ranks
        return memrefValsMaybe;
      }
    }
  }

  std::vector<scf::ForOp> nestedFor;
  OpBuilder::InsertionGuard guard(rewriter);

  SmallVector<Value> reducedVals;
  auto buildLoopBody =
      [&rewriter, &loc, &memrefValsMaybe, &reducedAxes, &rank,
       &reducedVals](llvm::SmallVector<Value> indexes) -> void {
    for (auto val : memrefValsMaybe) {
      MemRefType vecType = dyn_cast<MemRefType>(val.getType());
      if (!vecType) {
        reducedVals.push_back(val);
        continue;
      }

      SmallVector<OpFoldResult> viewOffset, viewSize,
          viewStride(rank, rewriter.getIndexAttr(1));
      std::vector<int64_t> reducedSize;

      int nestedForIdx = 0;
      for (int dim = 0; dim < rank; dim++) {
        if (reducedAxes.count(dim)) {
          viewOffset.push_back(indexes[nestedForIdx++]);
          viewSize.push_back(rewriter.getIndexAttr(1));
        } else {
          viewOffset.push_back(rewriter.getIndexAttr(0));
          viewSize.push_back(memref::getMixedSize(rewriter, loc, val, dim));

          reducedSize.push_back(vecType.getDimSize(dim));
        }
      }

      MemRefType reducedType = cast<MemRefType>(inferRankReducedResultType(
          reducedSize, vecType, viewOffset, viewSize, viewStride, reducedAxes));

      reducedVals.push_back(rewriter.create<memref::SubViewOp>(
          loc, reducedType, val, viewOffset, viewSize, viewStride));
    }
  };
  createNestedLoops(rewriter, loc, memrefVal, reducedAxes, buildLoopBody);

  return reducedVals;
}

// reduce the rank of the values(with type MemRefType) inside memrefValsMaybe,
// by wrapping them inside nested for loops. the scalar values inside will be
// returned intact.
//
// the indices of the reducing axis are in the range of [forRangeStart,
// forRangeEnd). these axis must have the same size in each reduced dimension.
//
// every reduced value will be converted to a subview of the original value,
// residing in the innest loop. all value reduced are aggregated in a collection
// and return. the sequence of the returned collection are guaranteed to obey
// the lexicial sequence in the block.
//
// Example:
//   memrefValsMaybe = {v1 : memref<1x8x16x32x64x128xi16>,
//                      v2 : memref<10x8x16x32x64x128xi16>,
//                      v3 : i16}
//   forRangeStart = 1
//   forRangeEnd = 4
//
//   will generate:
//     for i in [0, 8]
//       for j in [0, 16]
//         for k in [0, 32]
//           v1' = subview of v1 : memref<1x64x128xi16>
//           v2' = subview of v2 : memref<10x64x128xi16>
//     return {v1', v2', v3}
static SmallVector<Value> reduceMemrefsToNestedFor(PatternRewriter &rewriter,
                                                   Location loc,
                                                   ValueRange memrefValsMaybe,
                                                   int forRangeStart,
                                                   int forRangeEnd) {
  std::set<int> indices;
  for (int i = forRangeStart; i < forRangeEnd; ++i) {
    indices.insert(i);
  }

  return reduceMemrefsToNestedForUsingAxes(rewriter, loc, memrefValsMaybe,
                                           indices);
}

//===----------------------------------------------------------------------===//
// Patterns to convert a HIVMOp to func.call @external library
// implementation.
//===----------------------------------------------------------------------===//
class L12L0OpToLibraryCallPattern : public OpRewritePattern<hivm::L12L0Op> {
public:
  using OpRewritePattern<hivm::L12L0Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(L12L0Op op,
                                PatternRewriter &rewriter) const final {
    if (!hacc::utils::isAscend950(op->getParentOfType<ModuleOp>()))
      return op.emitOpError("requires an Ascend950 target");
    if (op->hasAttr("actual_batch"))
      return op.emitOpError("does not support 'actual_batch'");

    auto src = dyn_cast<MemRefType>(op.getSrc().getType());
    auto dst = dyn_cast<MemRefType>(op.getDst().getType());
    if (!src || !dst || src.getRank() != 4 || dst.getRank() != 4 ||
        !src.hasStaticShape() || !dst.hasStaticShape())
      return op.emitOpError(
          "requires static rank-4 source and destination memrefs");
    if (getOptionalHIVMAddressSpace(src) != AddressSpace::L1 ||
        (!op.isToL0A() && !op.isToL0B()))
      return op.emitOpError(
          "requires a cbuf source and a ca or cb destination");
    Type elem = src.getElementType();
    const bool isInt8 = elem.isSignlessInteger(8);
    if (elem != dst.getElementType() ||
        !(elem.isF16() || elem.isBF16() || elem.isF32() || isInt8))
      return op.emitOpError("requires matching f16, bf16, f32 or i8 element "
                            "types, got ")
             << elem << " and " << dst.getElementType();

    const int64_t elemBytes = elem.getIntOrFloatBitWidth() / 8;
    const int64_t c0 = 32 / elemBytes;
    if (failed(verifyLayout(op, src, c0, 512 * 1024 / elemBytes)) ||
        failed(verifyLayout(op, dst, c0, 64 * 1024 / elemBytes)))
      return failure();

    // All L1 descriptors use physical [outer, inner, 16, C0] order.
    // Transposition changes its interpretation from zN to nZ, not its rank.
    bool transposed = op.getIsTransposed();
    int64_t srcRows =
        transposed ? src.getDimSize(0) * c0 : src.getDimSize(1) * 16;
    int64_t srcCols =
        transposed ? src.getDimSize(1) * 16 : src.getDimSize(0) * c0;
    int64_t srcK = op.isToL0A() ? srcCols : srcRows;
    int64_t srcMN = op.isToL0A() ? srcRows : srcCols;
    int64_t idx = op.getKPartIdxAttr().getInt();
    int64_t part = op.getKPartAttr().getInt();
    int64_t ceil = op.getKPartCeilAttr().getInt();
    int64_t loops = op.getKPartLoopAttr().getInt();
    int64_t actual = op.getKPartActualAttr().getInt();
    int64_t mn = op.getMAttr().getInt();
    // Bound values before multiplication/rounding, including malformed i64
    // attributes. A partial final K tile reads the padded source fractals.
    if (idx < 0 || loops <= idx || part <= 0 || part > 512 * 1024 / elemBytes ||
        loops > (srcK + part - 1) / part || part % 16 != 0 || actual <= 0 ||
        actual > part || ceil != (actual + 15) / 16 * 16 ||
        (idx != loops - 1 && actual != part) || idx > srcK / part ||
        ceil > srcK - idx * part)
      return op.emitOpError("invalid K partition for source K extent ") << srcK;
    if (mn <= 0 || mn % 16 != 0 || mn > srcMN)
      return op.emitOpError("requires 'm' to be a positive multiple of 16 "
                            "within the source extent, got ")
             << mn;
    if (isInt8) {
      if (loops != 1 || part % c0 || actual != part)
        return op.emitOpError(
            "requires one full K tile with K divisible by 32 for i8 elements");
      // A byte transpose writes two 16x32 fractals per 32x32 source block.
      // Rounding M or N up would write past the requested destination tile.
      if (op.isToL0A() && transposed && mn % c0)
        return op.emitOpError(
            "requires M to be a multiple of 32 for transposed i8 copies to ca");
      if (op.isToL0B() && !transposed && mn % c0)
        return op.emitOpError("requires N to be a multiple of 32 for "
                              "non-transposed i8 copies to cb");
    }
    // Both L0A (zN) and L0B (nZ) store K along the first physical dimension.
    if (ceil > dst.getDimSize(0) * c0 || mn > dst.getDimSize(1) * 16)
      return op.emitOpError("destination is too small for the requested tile");

    SmallVector<Value> libParams = {op.getSrc(), op.getDst()};
    for (int64_t value : {idx, part, ceil, loops, actual, mn})
      libParams.push_back(rewriter.create<arith::ConstantIntOp>(
          op.getLoc(), value, /*width=*/64));
    std::string libName = "l12l0_cbuf_to_";
    libName += op.isToL0A() ? "ca_" : "cb_";
    libName += hivm::util::getTypeName(op.getLoc(), elem);
    if (transposed)
      libName += "_transpose";
    replaceWithLibCall(rewriter, op, libName, libParams, {});
    return success();
  }

private:
  static LogicalResult verifyLayout(L12L0Op op, MemRefType type, int64_t c0,
                                    int64_t capacity) {
    if (type.getDimSize(0) <= 0 || type.getDimSize(1) <= 0 ||
        type.getDimSize(0) > capacity || type.getDimSize(1) > capacity ||
        type.getDimSize(2) != 16 || type.getDimSize(3) != c0)
      return op.emitOpError(
                 "expected a physical tile of shape [outer, inner, 16, ")
             << c0 << "] within the memory space, got " << type;
    SmallVector<int64_t> strides;
    int64_t offset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(type, strides, offset)))
#else
    if (failed(type.getStridesAndOffset(strides, offset)))
#endif
      return op.emitOpError("requires a strided memref, got ") << type;
    const int64_t fractal = 16 * c0;
    // Only the outer stride can contain a parent-view gap. Inner fractals
    // must be dense; the CATLASS LoadData2D specialization cannot encode
    // arbitrary inner striding. Bound the span to the physical memory size.
    if (strides[3] != 1 || strides[2] != c0 || strides[1] != fractal ||
        strides[0] < type.getDimSize(1) * fractal || strides[0] > capacity ||
        strides[0] % fractal != 0 ||
        type.getDimSize(0) - 1 >
            (capacity - type.getDimSize(1) * fractal) / strides[0])
      return op.emitOpError("requires contiguous inner fractals and an aligned "
                            "outer stride within the memory space, got ")
             << type;
    int64_t span =
        (type.getDimSize(0) - 1) * strides[0] + type.getDimSize(1) * fractal;
    if (!ShapedType::isDynamic(offset) &&
        (offset < 0 || offset % fractal != 0 || offset > capacity - span))
      return op.emitOpError("requires a 512-byte aligned offset and a tile "
                            "that fits in the memory space, got ")
             << type;
    // Dynamic offsets are checked against the effective hardware address
    // by the template, before narrowing it to LocalTensor's uint32_t address.
    return success();
  }
};

class L12BTOpToLibraryCallPattern : public OpRewritePattern<hivm::L12BTOp> {
public:
  using OpRewritePattern<hivm::L12BTOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(L12BTOp op,
                                PatternRewriter &rewriter) const final {
    if (!hacc::utils::isAscend950(op->getParentOfType<ModuleOp>()))
      return op.emitOpError("requires an Ascend950 target");
    auto src = dyn_cast<MemRefType>(op.getSrc().getType());
    auto dst = dyn_cast<MemRefType>(op.getDst().getType());
    if (!src || !dst || getOptionalHIVMAddressSpace(src) != AddressSpace::L1 ||
        getOptionalHIVMAddressSpace(dst) != AddressSpace::BiasBUF)
      return op.emitOpError("requires a cbuf source and a biasbuf destination");

    Type srcElem = src.getElementType();
    Type dstElem = dst.getElementType();
    bool copiesToF32 = dstElem.isF32() &&
                       (srcElem.isF16() || srcElem.isBF16() || srcElem.isF32());
    bool copiesI32 = srcElem.isSignlessInteger(32) && dstElem == srcElem;
    if (!copiesToF32 && !copiesI32)
      return op.emitOpError(
                 "requires f16, bf16 or f32 to f32, or i32 to i32, got ")
             << srcElem << " to " << dstElem;

    // The frontend can emit index_cast of an integer constant for n.
    Value nValue = op.getN();
    if (auto cast = nValue.getDefiningOp<arith::IndexCastOp>())
      nValue = cast.getIn();
    APInt nBits;
    if (!matchPattern(nValue, m_ConstantInt(&nBits)))
      return op.emitOpError("requires 'n' to be constant");
    if (nBits.isNegative() || nBits.getLimitedValue() == 0 ||
        nBits.getLimitedValue() > 1024)
      return op.emitOpError("requires 'n' to be in [1, 1024] elements");
    int64_t n = static_cast<int64_t>(nBits.getZExtValue());
    // CATLASS uses 32-byte source blocks, with an even blockLen for B32.
    // All four supported pairs therefore transfer roundUp(n, 16) elements.
    int64_t paddedN = (n + 15) / 16 * 16;
    int64_t srcOffset, dstOffset;
    if (failed(verifyVector(op, src, paddedN, /*alignmentBytes=*/32,
                            /*capacityBytes=*/512 * 1024, srcOffset)) ||
        failed(verifyVector(op, dst, paddedN, /*alignmentBytes=*/64,
                            /*capacityBytes=*/4096, dstOffset)))
      return failure();

    Location loc = op.getLoc();
    Value srcVector = op.getSrc();
    if (src.getRank() > 1) {
      ReassociationIndices indices;
      for (int64_t i = 0; i < src.getRank(); ++i)
        indices.push_back(i);
      SmallVector<ReassociationIndices> groups{indices};
      auto vectorType =
          memref::CollapseShapeOp::computeCollapsedType(src, groups);
      srcVector = rewriter.create<memref::CollapseShapeOp>(loc, vectorType,
                                                           srcVector, groups);
    }

    // The RegBase ABI takes the effective BiasBUF byte address. The aligned
    // pointer excludes the memref offset.
    Value baseIndex = rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
        loc, op.getDst());
    Value base = rewriter.create<arith::IndexCastUIOp>(
        loc, rewriter.getI64Type(), baseIndex);
    auto i64 = [&](int64_t value) -> Value {
      return rewriter.create<arith::ConstantIntOp>(loc, value, 64);
    };
    // Check before narrowing in the template. Even an overflowing add cannot
    // turn an invalid base into a valid BT address: select an invalid sentinel.
    int64_t offsetBytes = dstOffset * 4;
    Value inRange = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ule, base,
        i64(4096 - offsetBytes - dst.getDimSize(dst.getRank() - 1) * 4));
    Value address = rewriter.create<arith::AddIOp>(loc, base, i64(offsetBytes));
    Value checkedAddress =
        rewriter.create<arith::SelectOp>(loc, inRange, address, i64(-1));
    std::string libName = "l12bt_" + hivm::util::getTypeName(loc, srcElem) +
                          "_to_" + hivm::util::getTypeName(loc, dstElem);
    replaceWithLibCall(rewriter, op, libName,
                       {srcVector, checkedAddress, i64(n)}, {});
    return success();
  }

private:
  static LogicalResult verifyVector(L12BTOp op, MemRefType type,
                                    int64_t paddedN, int64_t alignmentBytes,
                                    int64_t capacityBytes, int64_t &offset) {
    if (!type.hasStaticShape() || type.getRank() < 1 || type.getRank() > 4)
      return op.emitOpError("requires static memrefs of rank 1 to 4, got ")
             << type;
    for (int64_t i = 0; i < type.getRank() - 1; ++i)
      if (type.getDimSize(i) != 1)
        return op.emitOpError("requires singleton leading dimensions, got ")
               << type;
    SmallVector<int64_t> strides;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(type, strides, offset)))
#else
    if (failed(type.getStridesAndOffset(strides, offset)))
#endif
      return op.emitOpError("requires a strided memref, got ") << type;
    // Parent strides on singleton dimensions never participate in the copy.
    // VectorLayout itself has unit stride and cannot gather a strided vector.
    if (strides.back() != 1 || llvm::any_of(strides, [](int64_t stride) {
          return ShapedType::isDynamic(stride) || stride <= 0;
        }))
      return op.emitOpError("requires positive static strides and unit "
                            "innermost stride, got ")
             << type;
    if (ShapedType::isDynamic(offset))
      return op.emitOpError("requires a static memref offset, got ") << type;
    int64_t elemBytes = type.getElementType().getIntOrFloatBitWidth() / 8;
    int64_t size = type.getDimSize(type.getRank() - 1);
    int64_t capacity = capacityBytes / elemBytes;
    if (size < paddedN)
      return op.emitOpError("requires storage for at least ")
             << paddedN << " elements after padding, got " << type;
    if (size > capacity || offset < 0 || offset > capacity - size)
      return op.emitOpError("requires the memref to fit in ")
             << capacityBytes << " bytes, got " << type;
    if (offset % (alignmentBytes / elemBytes) != 0)
      return op.emitOpError("requires a ")
             << alignmentBytes << "-byte aligned offset, got " << type;
    return success();
  }
};

// The independent L0 instruction has no L1 scheduling or implicit storage.
class MmadL0OpToLibraryCallPattern : public OpRewritePattern<MmadL0Op> {
public:
  using OpRewritePattern<MmadL0Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(MmadL0Op op,
                                PatternRewriter &rewriter) const final {
    if (!hacc::utils::isAscend950(op->getParentOfType<ModuleOp>()))
      return op.emitOpError("requires an Ascend950 target");
    if (op->hasAttr("actual_batch") || op.getEnable_HF32() || op.getEnable_I4())
      return op.emitOpError(
          "does not support 'actual_batch', 'enable_HF32' or 'enable_I4'");
    if (!op.getDisableGemv() ||
        !matchPattern(op.getKDirectionAlign(), m_Zero()))
      return op.emitOpError("requires 'disable_gemv' to be true and "
                            "'k_direction_align' to be constant false");
    if ((!op.getBias() && !matchPattern(op.getIsWithBias(), m_Zero())) ||
        (op.getBias() && !matchPattern(op.getIsWithBias(), m_One())))
      return op.emitOpError("requires 'is_with_bias' to be constant and "
                            "match the presence of the bias operand");
    if (!op.getUnitFlagCond().empty() || op.getUnitFlagGroupIdAttr())
      return op.emitOpError("does not support 'unit_flag_cond' or "
                            "'unit_flag_group_id'");
    UNIT_FLAG unitFlag = UNIT_FLAG::DISABLED;
    if (auto modes = op.getUnitFlagModeAttr(); modes && !modes.empty()) {
      if (modes.size() != 1)
        return op.emitOpError(
                   "expected a single mode in 'unit_flag_mode', got ")
               << modes.size();
      unitFlag = cast<UnitFlagAttr>(modes[0]).getUnitFlag();
      if (unitFlag == UNIT_FLAG::RESERVED)
        return op.emitOpError("does not support the RESERVED unit flag mode");
    }

    int64_t m, k, n;
    if (failed(getExtent(op, op.getRealM(), "real_m", m)) ||
        failed(getExtent(op, op.getRealK(), "real_k", k)) ||
        failed(getExtent(op, op.getRealN(), "real_n", n)))
      return failure();
    auto a = dyn_cast<MemRefType>(op.getA().getType());
    auto b = dyn_cast<MemRefType>(op.getB().getType());
    auto c = dyn_cast<MemRefType>(op.getC().getType());
    if (!a || !b || !c || op->getNumResults() != 0)
      return op.emitOpError("requires buffer semantics");
    if (getOptionalHIVMAddressSpace(a) != AddressSpace::L0A ||
        getOptionalHIVMAddressSpace(b) != AddressSpace::L0B ||
        getOptionalHIVMAddressSpace(c) != AddressSpace::L0C)
      return op.emitOpError("requires A in ca, B in cb and C in cc");
    Type operandType = a.getElementType();
    if (operandType != b.getElementType())
      return op.emitOpError(
                 "requires A and B to have the same element type, got ")
             << operandType << " and " << b.getElementType();
    const bool isInt8 = operandType.isSignlessInteger(8);
    if (isInt8) {
      if (!c.getElementType().isSignlessInteger(32))
        return op.emitOpError("requires an i32 accumulator for i8 inputs, got ")
               << c.getElementType();
      if (k % 32)
        return op.emitOpError(
                   "requires K to be a multiple of 32 for i8 inputs, got ")
               << k;
      if (op.getBias())
        return op.emitOpError("does not support bias with i8 inputs");
    } else {
      if (!operandType.isF16() && !operandType.isBF16())
        return op.emitOpError("requires f16, bf16 or i8 inputs, got ")
               << operandType;
      if (!c.getElementType().isF32())
        return op.emitOpError(
                   "requires an f32 accumulator for f16 or bf16 inputs, got ")
               << c.getElementType();
      if (unitFlag != UNIT_FLAG::DISABLED)
        return op.emitOpError("requires i8 inputs to enable the unit flag");
    }
    const int64_t c0 = isInt8 ? 32 : 16;
    int64_t offset;
    // TileMmadTla uses .data() and M/N/K, not layout strides. Require exact
    // compact physical tiles; a capacity-sized or parent-strided view cannot
    // be made correct by merely attaching a different CATLASS layout.
    if (failed(verifyStorage(op, a, {k / c0, m / 16, 16, c0}, 64 * 1024, 512,
                             offset)) ||
        failed(verifyStorage(op, b, {k / c0, n / 16, 16, c0}, 64 * 1024, 512,
                             offset)) ||
        failed(verifyStorage(op, c, {n / 16, m / 16, 16, 16}, 256 * 1024, 1024,
                             offset)))
      return failure();
    int64_t biasOffset = 0;
    if (op.getBias()) {
      auto bias = dyn_cast<MemRefType>(op.getBias().getType());
      if (!bias || !bias.getElementType().isF32() ||
          getOptionalHIVMAddressSpace(bias) != AddressSpace::BiasBUF)
        return op.emitOpError("requires an f32 memref in biasbuf for the bias");
      if (failed(verifyStorage(op, bias, {n}, 4096, 64, biasOffset)))
        return failure();
      // Unlike L0 descriptors, BT crosses the library boundary as a byte
      // address, using its statically verified offset exactly once.
      if (ShapedType::isDynamic(biasOffset))
        return op.emitOpError("requires a static bias memref offset");
    }

    Location loc = op.getLoc();
    auto i64 = [&](int64_t value) -> Value {
      return rewriter.create<arith::ConstantIntOp>(loc, value, 64);
    };
    SmallVector<Value> params{op.getA(), op.getB(), op.getC()};
    std::string name = "mmadl0_" + hivm::util::getTypeName(loc, operandType) +
                       "_to_" +
                       hivm::util::getTypeName(loc, c.getElementType());
    if (op.getBias()) {
      Value baseIndex = rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
          loc, op.getBias());
      Value base = rewriter.create<arith::IndexCastUIOp>(
          loc, rewriter.getI64Type(), baseIndex);
      Value inRange =
          rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, base,
                                         i64(4096 - biasOffset * 4 - n * 4));
      Value address =
          rewriter.create<arith::AddIOp>(loc, base, i64(biasOffset * 4));
      params.push_back(
          rewriter.create<arith::SelectOp>(loc, inRange, address, i64(-1)));
      name += "_bias";
    }
    // Explicit i64 scalars avoid dependence on the index width and C++ bool
    // extension conventions. ABI order is A, B, C, [BT], M, K, N, [clear],
    // [unit flag].
    llvm::append_range(params, SmallVector<Value>{i64(m), i64(k), i64(n)});
    if (!op.getBias())
      params.push_back(rewriter.create<arith::ExtUIOp>(
          loc, rewriter.getI64Type(), op.getInitCondition()));
    if (isInt8)
      params.push_back(i64(static_cast<int64_t>(unitFlag)));
    replaceWithLibCall(rewriter, op, name, params, {});
    return success();
  }

private:
  static LogicalResult getExtent(MmadL0Op op, Value value, StringRef name,
                                 int64_t &extent) {
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
      value = cast.getIn();
    APInt bits;
    if (!matchPattern(value, m_ConstantInt(&bits)))
      return op.emitOpError("requires '") << name << "' to be constant";
    if (bits.isNegative() || bits.getLimitedValue() == 0 ||
        bits.getLimitedValue() > 2048 || bits.getLimitedValue() % 16 != 0)
      return op.emitOpError("requires '")
             << name << "' to be a multiple of 16 in [16, 2048]";
    extent = bits.getZExtValue();
    return success();
  }

  static LogicalResult verifyStorage(MmadL0Op op, MemRefType type,
                                     ArrayRef<int64_t> shape,
                                     int64_t capacityBytes,
                                     int64_t alignmentBytes, int64_t &offset) {
    if (type.getShape() != shape)
      return op.emitOpError("expected a physical tile of shape [")
             << shape << "], got " << type;
    SmallVector<int64_t> strides;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(type, strides, offset)))
#else
    if (failed(type.getStridesAndOffset(strides, offset)))
#endif
      return op.emitOpError("requires a strided memref, got ") << type;
    int64_t size = 1;
    for (int64_t i = type.getRank() - 1; i >= 0; --i) {
      if (strides[i] != size)
        return op.emitOpError("expected stride ")
               << size << " in dimension " << i << ", got " << strides[i];
      size *= shape[i];
    }
    int64_t bytes = type.getElementType().getIntOrFloatBitWidth() / 8;
    if (size > capacityBytes / bytes ||
        (!ShapedType::isDynamic(offset) &&
         (offset < 0 || offset > capacityBytes / bytes - size ||
          offset % (alignmentBytes / bytes) != 0)))
      return op.emitOpError("requires a ")
             << alignmentBytes
             << "-byte aligned offset and a tile that fits in " << capacityBytes
             << " bytes, got " << type;
    return success();
  }
};

class MmadL1OpToLibraryCallPattern : public OpRewritePattern<hivm::MmadL1Op> {
public:
  using OpRewritePattern<hivm::MmadL1Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(MmadL1Op op,
                                PatternRewriter &rewriter) const final {
    // inputs
    SmallVector<Value> libParams =
        op.getInputOperands(/*includeSyncRelatedArgs=*/false);

    // outputs
    libParams.push_back(op.getC());

    // additional sync arguments
    SmallVector<Value> additionalArgs;
    genAdditionalFunctionArgs(op, additionalArgs, rewriter);
    libParams.append(additionalArgs.begin(), additionalArgs.end());

    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }

private:
  void genAdditionalFunctionArgs(MmadL1Op op,
                                 SmallVector<Value> &additionalArgs,
                                 PatternRewriter &rewriter) const {
    if (op.getSyncRelatedArgs().empty()) {
      auto negOneDefaultValue = rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(-1));
      op.getSyncRelatedArgsMutable().assign(ValueRange(
          SmallVector<Value>(op.getNumSyncRelatedArgs(), negOneDefaultValue)));
    }

    auto syncRelatedArgs = op.getSyncRelatedArgs();
    additionalArgs.push_back(op.getPingPongSignalLibValue(rewriter));
    std::copy(syncRelatedArgs.begin(), syncRelatedArgs.end(),
              std::back_inserter(additionalArgs));

    additionalArgs.push_back(op.getUnitFlagModeLibValue(rewriter));
    additionalArgs.push_back(op.getUnitFlagGroupIdValue(rewriter));
  }
};

class Conv1DL1OpToLibraryCallPattern
    : public OpRewritePattern<hivm::Conv1DL1Op> {
public:
  using OpRewritePattern<hivm::Conv1DL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::Conv1DL1Op op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> libParams = op.getLibraryCallOperands(rewriter);
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }
};

class Conv2DL1OpToLibraryCallPattern
    : public OpRewritePattern<hivm::Conv2DL1Op> {
public:
  using OpRewritePattern<hivm::Conv2DL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::Conv2DL1Op op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> libParams = op.getLibraryCallOperands(rewriter);
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }
};

class BatchMmadL1OpToLibraryCallPattern
    : public OpRewritePattern<hivm::BatchMmadL1Op> {
public:
  using OpRewritePattern<hivm::BatchMmadL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(BatchMmadL1Op op,
                                PatternRewriter &rewriter) const final {
    if (!op.getPerChannelBias()) {
      if (op.getSyncRelatedArgs().empty()) {
        auto negOneDefaultValue = rewriter.create<arith::ConstantOp>(
            op->getLoc(), rewriter.getI64Type(),
            rewriter.getI64IntegerAttr(-1));
        SmallVector<Value> syncArgs(op.getNumSyncRelatedArgs(),
                                    negOneDefaultValue);
        syncArgs[4] = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
        syncArgs[5] = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
        syncArgs[6] = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
        op.getSyncRelatedArgsMutable().assign(syncArgs);
      }
      SmallVector<Value> libParams =
          op.getInputOperands(/*includeSyncRelatedArgs=*/false);
      libParams.push_back(op.getC());
      libParams.push_back(op.getPingPongSignalLibValue(rewriter));
      SmallVector<Value> syncArgs(op.getSyncRelatedArgs().begin(),
                                  op.getSyncRelatedArgs().end());
      llvm::append_range(libParams, syncArgs);
      libParams.push_back(op.getUnitFlagModeLibValue(rewriter));
      libParams.push_back(op.getUnitFlagGroupIdValue(rewriter));
      replaceWithLibCall(
          rewriter, op,
          cast<OpWithLibraryFunction>(op.getOperation())
              .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
          libParams, {});
      return success();
    }

    if (op.getSyncRelatedArgs().empty()) {
      auto negOneDefaultValue = rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(-1));
      SmallVector<Value> syncArgs(op.getNumSyncRelatedArgs(),
                                  negOneDefaultValue);
      // mma_tile's L0A/L0B ping-pong waits on M->MTE1 event 0/1. GraphSync
      // initializes and drains those events around all MMAD-like operations.
      syncArgs[5] = rewriter.create<arith::ConstantOp>(
          op.getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
      syncArgs[6] = rewriter.create<arith::ConstantOp>(
          op.getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));
      op.getSyncRelatedArgsMutable().assign(syncArgs);
    }
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    size_t batchPrefix = fnName.find("batch_mma_tile");
    assert(batchPrefix != std::string::npos &&
           "expected BatchMmad library function name");
    fnName.replace(batchPrefix, std::string("batch_mma_tile").size(),
                   "mma_tile");

    ModuleOp mod = op->getParentOfType<ModuleOp>();
    Location loc = op.getLoc();
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value batch = rewriter.create<memref::DimOp>(loc, op.getA(), 0);
    Value pingPongSignal = op.getPingPongSignalLibValue(rewriter);
    auto loop = rewriter.create<scf::ForOp>(loc, zero, batch, one);

    rewriter.setInsertionPointToStart(loop.getBody());
    Value matrixA =
        createBatchSlice(op.getA(), loop.getInductionVar(), rewriter, loc);
    Value matrixB =
        createBatchSlice(op.getB(), loop.getInductionVar(), rewriter, loc);
    Value matrixC =
        createBatchSlice(op.getC(), loop.getInductionVar(), rewriter, loc);

    SmallVector<Value> libParams{
        matrixA,       matrixB,       op.getInitCondition(),
        op.getRealM(), op.getRealK(), op.getRealN(),
        matrixC};
    libParams.push_back(pingPongSignal);
    llvm::append_range(libParams, op.getSyncRelatedArgs());
    libParams.push_back(op.getUnitFlagModeLibValue(rewriter));
    libParams.push_back(op.getUnitFlagGroupIdValue(rewriter));
    createLibCall(rewriter, op, mod, fnName, libParams, {});

    rewriter.eraseOp(op);
    return success();
  }

private:
  static Value createBatchSlice(Value value, Value batchIdx,
                                PatternRewriter &rewriter, Location loc) {
    auto type = cast<MemRefType>(value.getType());
    assert(type.getRank() == 5 && "expected a rank-5 batch matrix tile");

    SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides(type.getRank(), rewriter.getIndexAttr(1));
    offsets[0] = batchIdx;
    sizes.push_back(rewriter.getIndexAttr(1));
    for (int64_t dim = 1; dim < type.getRank(); ++dim) {
      if (type.isDynamicDim(dim))
        sizes.push_back(
            rewriter.create<memref::DimOp>(loc, value, dim).getResult());
      else
        sizes.push_back(rewriter.getIndexAttr(type.getDimSize(dim)));
    }

    SmallVector<int64_t> reducedShape(type.getShape().drop_front());
    auto reducedType = cast<MemRefType>(inferRankReducedResultType(
        reducedShape, type, offsets, sizes, strides, {0}));
    return rewriter.create<memref::SubViewOp>(loc, reducedType, value, offsets,
                                              sizes, strides);
  }
};

class MMmadMxL1OpToLibraryCallPattern
    : public OpRewritePattern<hivm::MmadMxL1Op> {
public:
  using OpRewritePattern<hivm::MmadMxL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(MmadMxL1Op op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> libParams =
        op.getInputOperands(/*includeSyncRelatedArgs=*/false);
    libParams.insert(libParams.begin(), op.getC());

    // additional sync arguments
    SmallVector<Value> additionalArgs;
    genAdditionalFunctionArgs(op, additionalArgs, rewriter);
    libParams.append(additionalArgs.begin(), additionalArgs.end());

    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }

private:
  void genAdditionalFunctionArgs(MmadMxL1Op op,
                                 SmallVector<Value> &additionalArgs,
                                 PatternRewriter &rewriter) const {
    if (op.getSyncRelatedArgs().empty()) {
      auto negOneDefaultValue = rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getI64Type(), rewriter.getI64IntegerAttr(-1));
      op.getSyncRelatedArgsMutable().assign(ValueRange(
          SmallVector<Value>(op.getNumSyncRelatedArgs(), negOneDefaultValue)));
    }

    auto syncRelatedArgs = op.getSyncRelatedArgs();
    additionalArgs.push_back(op.getPingPongSignalLibValue(rewriter));
    std::copy(syncRelatedArgs.begin(), syncRelatedArgs.end(),
              std::back_inserter(additionalArgs));
  }
};

class ND2NZOpToLibraryCallPattern : public OpRewritePattern<hivm::ND2NZOp> {
public:
  using OpRewritePattern<hivm::ND2NZOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(ND2NZOp op,
                                PatternRewriter &rewriter) const final {
    if (!op.getDstContinuous()) {
      op->emitError(
          "ND2NZOp's library function implementation requires continuous dst!");
      return failure();
    }
    if (isPreAllocationEnabled(op) &&
        cast<MemRefType>(op.getSrc().getType()).getRank() == 3)
      return op.emitOpError(
          "pre_alloc is not supported for batched ND2NZ lowering yet");

    // The template writes this straight into the MTE2 descriptor's cache
    // control field.  It is always passed, so the callee signature does not
    // depend on whether the attribute was set; absent means the hardware
    // default of 0.
    int64_t l2CacheMode = 0;
    if (auto modeAttr = op.getL2CacheModeAttr())
      l2CacheMode = modeAttr.getInt();

    SmallVector<Value> inputOperands(op->getOperands());
    inputOperands.push_back(
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), l2CacheMode, 32));

    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       inputOperands, {});
    return success();
  }
};

class LoadMXScaleOpToLibraryCallPattern
    : public OpRewritePattern<hivm::LoadMXScaleOp> {
public:
  using OpRewritePattern<hivm::LoadMXScaleOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(LoadMXScaleOp op,
                                PatternRewriter &rewriter) const final {

    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       op->getOperands(), {});
    return success();
  }
};

class NCHW2NC1HWC0OpToLibraryCallPattern
    : public OpRewritePattern<hivm::NCHW2NC1HWC0Op> {
public:
  using OpRewritePattern<hivm::NCHW2NC1HWC0Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(NCHW2NC1HWC0Op op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> operands;
    operands.append(op->getOperands().begin(), op->getOperands().end());
    operands.push_back(
        rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getGroups(), 64));
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       operands, {});
    return success();
  }
};

class NCHW2C1HWNC0OpToLibraryCallPattern
    : public OpRewritePattern<hivm::NCHW2C1HWNC0Op> {
public:
  using OpRewritePattern<hivm::NCHW2C1HWNC0Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(NCHW2C1HWNC0Op op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> operands;
    operands.append(op->getOperands().begin(), op->getOperands().end());
    operands.push_back(
        rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getGroups(), 64));
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       operands, {});
    return success();
  }
};

class NZ2NDOpToLibraryCallPattern : public OpRewritePattern<hivm::NZ2NDOp> {
  using OpRewritePattern<hivm::NZ2NDOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::NZ2NDOp op,
                                PatternRewriter &rewriter) const final {
    // TODO: merge this with ND2NZOpToLibraryCallPattern
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       op->getOperands(), {});
    return success();
  }
};

class L12UBOpToLibraryCallPattern : public OpRewritePattern<hivm::L12UBOp> {
  using OpRewritePattern<hivm::L12UBOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::L12UBOp op,
                                PatternRewriter &rewriter) const final {
    // TODO: merge this with L12UBOpToLibraryCallPattern
    SmallVector<Value> libCallOperands = op->getOperands();
    // The template receives the target AIV sub-block as its last argument.
    libCallOperands.push_back(rewriter.create<arith::ConstantIntOp>(
        op->getLoc(), op.getSubBlockIdx(), 64));
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libCallOperands, {});
    return success();
  }
};

class FixpipeOpToLibraryCallPattern : public OpRewritePattern<hivm::FixpipeOp> {
public:
  using OpRewritePattern<hivm::FixpipeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(FixpipeOp op,
                                PatternRewriter &rewriter) const final {
    // Only the final library call needs the registered DEQF16 buffer ranks.
    if (op.getPreQuant() == FixpipePreQuantMode::DEQF16) {
      auto src = dyn_cast<MemRefType>(op.getSrc().getType());
      auto dst = dyn_cast<MemRefType>(op.getDst().getType());
      if (!src || !dst || src.getRank() != 4 || dst.getRank() != 2)
        return op.emitOpError("DEQF16 library call requires 4D-to-2D buffers");
    }

    SmallVector<Value> additionalArgs;
    genAdditionalFunctionArgs(op, additionalArgs, rewriter);

    // A rank-5 L0C draining into a rank-3 GM or UB buffer resolves to the
    // batched library function, which walks the batch via ND_PARA. That keeps
    // one fixpipe paired with the single unit flag update BatchL1Mmad raises
    // on its final mmad.
    SmallVector<Value> libCallOperands;
    libCallOperands.push_back(op.getSrc());
    libCallOperands.push_back(op.getDst());
    libCallOperands.append(additionalArgs);

    // The fixpipe carries the atomic kind as an attribute; program the control
    // bits around the write here.
    Location loc = op.getLoc();
    std::optional<AtomicKind> atomicKind = op.getAtomicKind();
    Type atomicType = getElementTypeOrSelf(op.getDst().getType());
    if (atomicKind)
      hivm::util::emitAtomicCtrlOps(rewriter, loc, *atomicKind, atomicType);

    func::CallOp call =
        createLibCall(rewriter, op, op->template getParentOfType<ModuleOp>(),
                      cast<OpWithLibraryFunction>(op.getOperation())
                          .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                      libCallOperands, /*resultTypes=*/{});
    rewriter.replaceOp(op, call);

    if (atomicKind && *atomicKind != AtomicKind::NONE) {
      rewriter.setInsertionPointAfter(call);
      hivm::util::emitAtomicCtrlOps(rewriter, loc, AtomicKind::NONE,
                                    atomicType);
    }
    return success();
  }

private:
  static void genPreQuant(FixpipeOp op, PatternRewriter &rewriter,
                          Value &preQuant) {
    // TODO, after inlinefipipe finish, delete this func
    if (static_cast<uint32_t>(op.getPreQuant()) != 0) {
      return;
    }

    Type srcElemType = getElementTypeOrSelf(op.getSrcOperandType());
    Type dstElemType = getElementTypeOrSelf(op.getDstOperandType());
    if (srcElemType.isF32() && dstElemType.isF16()) {
      const int32_t preQuantVal =
          static_cast<int32_t>(FixpipePreQuantMode::F322F16);
      preQuant =
          rewriter.create<arith::ConstantIntOp>(op->getLoc(), preQuantVal, 64);
      return;
    }
    if (srcElemType.isF32() && dstElemType.isBF16()) {
      const int32_t preQuantVal =
          static_cast<int32_t>(FixpipePreQuantMode::F322BF16);
      preQuant =
          rewriter.create<arith::ConstantIntOp>(op->getLoc(), preQuantVal, 64);
      return;
    }
    if (srcElemType.isInteger(32) && // special case source of 32 bits
        dstElemType.isInteger(8)) {  // special case target of 8 bits
      const int32_t preQuantVal =
          static_cast<int32_t>(FixpipePreQuantMode::S322I8);
      preQuant =
          rewriter.create<arith::ConstantIntOp>(op->getLoc(), preQuantVal, 64);
      return;
    }
  }

  void genAdditionalFunctionArgs(FixpipeOp op,
                                 SmallVector<Value> &additionalArgs,
                                 PatternRewriter &rewriter) const {
    const uint32_t preQuantVal = static_cast<uint32_t>(op.getPreQuant());
    Value preQuant =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), preQuantVal, 64);
    Value quantScale = op.getQuantScale();
    const uint32_t preReluVal = static_cast<uint32_t>(op.getPreRelu());
    Value preRelu =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), preReluVal, 64);
    Value channelSplit = rewriter.create<arith::ConstantIntOp>(
        op->getLoc(), op.getChannelSplit(), 1);
    Value c0PadEn =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), op.getC0PadEn(), 1);
    Value unitFlagMode = op.getUnitFlagModeLibValue(rewriter);
    Value unitFlagGroupId = op.getUnitFlagGroupIdValue(rewriter);

    genPreQuant(op, rewriter, preQuant);
    additionalArgs.push_back(preQuant);
    if (quantScale) {
      if (quantScale.getType() != rewriter.getF32Type())
        quantScale = rewriter.create<arith::ExtFOp>(
            op->getLoc(), rewriter.getF32Type(), quantScale);
      additionalArgs.push_back(quantScale);
    } else
      additionalArgs.push_back(rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getF32FloatAttr(1.0)));
    additionalArgs.push_back(preRelu);
    additionalArgs.push_back(channelSplit);
    additionalArgs.push_back(c0PadEn);
    additionalArgs.push_back(unitFlagMode);
    additionalArgs.push_back(unitFlagGroupId);

    auto dualDstEnum = op.getDualDstMode().getDualDstMode();
    if (dualDstEnum != FixpipeDualDstMode::NO_DUAL) {
      int8_t dualDstVal = static_cast<int8_t>(dualDstEnum);
      Value dualDstMode =
          rewriter.create<arith::ConstantIntOp>(op->getLoc(), dualDstVal, 8);
      additionalArgs.push_back(dualDstMode);
    } else if (dstIsUB(op)) {
      // Single-destination L0C->UB fixpipe: the target sub-block is a bool
      // argument (0 -> sub-block 0's UB, 1 -> sub-block 1's).
      bool subBlockId = op.getSubBlockIdx() != FixpipeSubBlock::SUB_BLOCK_0;
      additionalArgs.push_back(rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getBoolAttr(subBlockId)));
    }
  }

  /// True when the fixpipe destination is a UB memref
  static bool dstIsUB(FixpipeOp op) {
    auto memref = dyn_cast<BaseMemRefType>(op.getDst().getType());
    if (!memref)
      return false;
    auto space = dyn_cast_if_present<AddressSpaceAttr>(memref.getMemorySpace());
    return space && space.getAddressSpace() == hivm::AddressSpace::UB;
  }
};

//===----------------------------------------------------------------------===//
// Multi-dimensional Op Translation
//===----------------------------------------------------------------------===//

template <typename SourceOp>
class MultiDimOpToLibraryCallPattern : public OpRewritePattern<SourceOp> {
public:
  explicit MultiDimOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : OpRewritePattern<SourceOp>(context, benefit, generatedNames) {}

  virtual ~MultiDimOpToLibraryCallPattern() = default;

protected:
  /// Creates a constant index type.
  Value constantIndex(PatternRewriter &rewriter, Location lc, int64_t i) const {
    return rewriter.create<arith::ConstantIndexOp>(lc, i);
  }

  /// Creates a constant I32 type.
  Value constantI32(PatternRewriter &rewriter, Location loc, int64_t i) const {
    return rewriter.create<arith::ConstantIntOp>(loc, i,
                                                 32); // for const 32 type
  }

  Value constant(PatternRewriter &rewriter, Location loc, int64_t i,
                 Type t) const {
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    return rewriter.create<arith::ConstantIntOp>(loc, i, t);
#else
    return rewriter.create<arith::ConstantIntOp>(loc, t, i);
#endif
  }

  virtual SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const {
    SmallVector<Value> hivmOperands;
    auto structuredOp = dyn_cast_if_present<HIVMStructuredOp>(op);
    for (OpOperand *operand :
         structuredOp.getHIVMOperands(includeExtraBuffer)) {
      Value value = operand->get();
      hivmOperands.push_back(value);
    }
    return hivmOperands;
  }
};

// Library-call lowering shared by cum ops that carry an optional temp buffer
// and lower to `<op>_<rank>d_<dtype>_dim<cumDim>` template functions
// (vcumsum/vcummax/vcummin).
template <typename CumOpWithTemp>
class CumOpWithTempToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<CumOpWithTemp> {
public:
  explicit CumOpWithTempToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<CumOpWithTemp>(context, benefit,
                                                      generatedNames) {}

  LogicalResult matchAndRewrite(CumOpWithTemp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    auto src = op.getSrc();
    auto dst = op.getDst();
    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    SmallVector<Value> operands = {src, dst};

    auto tempBuffer = op.getTempBuffer();
    if (tempBuffer) {
      operands.push_back(tempBuffer);
    } else {
      operands.push_back(dst);
    }

    rewriter.setInsertionPoint(op);

    bool isReverse = op.getReverse();
    Value isReverseValue = rewriter.create<mlir::arith::ConstantOp>(
        op->getLoc(), rewriter.getBoolAttr(isReverse));
    operands.push_back(isReverseValue);

    // cummax/cummin take a trailing propagateNan flag selecting the float NaN
    // semantics (max/minimum vs max/minnum). cumsum has no such argument.
    if constexpr (std::is_same_v<CumOpWithTemp, hivm::VCummaxOp> ||
                  std::is_same_v<CumOpWithTemp, hivm::VCumminOp>) {
      Value propagateNanValue = rewriter.create<mlir::arith::ConstantOp>(
          op->getLoc(), rewriter.getBoolAttr(op.getPropagateNan()));
      operands.push_back(propagateNanValue);
    }

    auto libCallName = cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    createLibCall(rewriter, op, mod, libCallName, operands, {});
    rewriter.eraseOp(op);
    return success();
  }
};

[[maybe_unused]]
/// Adds dimension identifier for different multi-dimensional ops.
std::string addDimName(int64_t rank, int64_t maxOpRank) {
  assert(rank > 0 && "Invalid operand rank.");
  assert(maxOpRank > 0 && "Invalid max operand rank.");
  return std::to_string(std::min(rank, maxOpRank)) + "d";
}

class MatmulOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::MatmulOp> {
public:
  explicit MatmulOpToLibraryCallPattern(MLIRContext *context,
                                        PatternBenefit benefit = 1,
                                        ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::MatmulOp>(context, benefit,
                                                       generatedNames) {}

  LogicalResult matchAndRewrite(MatmulOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    SmallVector<Value> libParams = {op.getA(), op.getB(), op.getC()};
    if (op.getBias()) {
      libParams.push_back(op.getBias());
    }
    if (op.getDescale() && op.getDescaleMode() &&
        op.getDescaleMode().value() != hivm::DescaleMode::DescaleNull) {
      libParams.push_back(op.getDescale());
    }
    if (op.getTilingParams()) {
      libParams.push_back(op.getTilingParams());
    }
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }
};

class MixMatmulOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::MixMatmulOp> {
public:
  explicit MixMatmulOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::MixMatmulOp>(context, benefit,
                                                          generatedNames) {}

  LogicalResult matchAndRewrite(MixMatmulOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    SmallVector<Value> libParams = {op.getA(), op.getB(), op.getC()};
    if (op.getBias()) {
      libParams.push_back(op.getBias());
    }
    if (op.getDescale() && op.getDescaleMode() &&
        op.getDescaleMode().value() != hivm::DescaleMode::DescaleNull) {
      libParams.push_back(op.getDescale());
    }
    for (auto vecIn : op.getPostVecFuncIns()) {
      libParams.push_back(vecIn);
    }
    for (auto workIn : op.getWorkspaceIns()) {
      libParams.push_back(workIn);
    }
    if (op.getTilingParams()) {
      libParams.push_back(op.getTilingParams());
    }
    if (op.getCommParams()) {
      libParams.push_back(op.getCommParams());
    }
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }
};

class MixGroupMatmulOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::MixGroupMatmulOp> {
public:
  explicit MixGroupMatmulOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::MixGroupMatmulOp>(context, benefit,
                                                               generatedNames) {
  }

  LogicalResult matchAndRewrite(MixGroupMatmulOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    SmallVector<Value> libParams = {op.getB(), op.getA(), op.getC()};
    if (op.getBias()) {
      libParams.push_back(op.getBias());
    }
    if (op.getDescale() && op.getDescaleMode() &&
        op.getDescaleMode().value() != hivm::DescaleMode::DescaleNull) {
      libParams.push_back(op.getDescale());
    }
    for (auto vecOut : op.getPostVecFuncOuts()) {
      libParams.push_back(vecOut);
    }
    for (auto vecIn : op.getPostVecFuncIns()) {
      libParams.push_back(vecIn);
    }
    libParams.push_back(op.getTokensPerExpert());
    for (auto workIn : op.getWorkspaceIns()) {
      libParams.push_back(workIn);
    }
    if (op.getTilingParams()) {
      libParams.push_back(op.getTilingParams());
    }
    if (op.getCommParams()) {
      libParams.push_back(op.getCommParams());
    }
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       libParams, {});
    return success();
  }
};

template <typename CopyOpType>
class CopyOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<CopyOpType> {
public:
  explicit CopyOpToLibraryCallPattern(MLIRContext *context,
                                      PatternBenefit benefit = 1,
                                      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<CopyOpType>(context, benefit,
                                                   generatedNames) {}

  LogicalResult matchAndRewrite(CopyOpType op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    MemRefType srcType = dyn_cast<MemRefType>(op.getSrcOperandType());

    int64_t rank = srcType.getRank();
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);

    if constexpr (std::is_same_v<CopyOpType, hivm::LoadOp>) {
      if (!op.isSpanPaddedLoad() && op.getBroadcastAxesAttr() &&
          ((op.getPadMode() &&
            op.getPadModeAttr().getPadmode() != PadMode::PadNull) ||
           op.getPadValue() || op.getLeftPaddingNum() ||
           op.getRightPaddingNum()))
        return op.emitOpError("broadcast_axes cannot be combined with padding "
                              "in the legacy load form");
      if (op.isSpanPaddedLoad()) {
        // The span templates are instantiated for rank 2/3 only, and the
        // element-type set they register excludes 64-bit types.
        Type elementType = srcType.getElementType();
        bool supportedType =
            elementType.isInteger(8) || elementType.isInteger(16) ||
            elementType.isInteger(32) || elementType.isF16() ||
            elementType.isBF16() || elementType.isF32() ||
            elementType.isFloat8E4M3FN() || elementType.isFloat8E5M2();
        if ((rank != 2 && rank != 3) || !supportedType)
          return op.emitOpError(
              "span padding is only available for rank 2/3 loads of the "
              "registered element types");
        fnName += "_span";
      }
      if (op->hasAttr(kDisableDCacheAttr) &&
          getHIVMAddressSpace(op.getSrc().getType()) == AddressSpace::GM &&
          getHIVMAddressSpace(op.getDst().getType()) == AddressSpace::UB)
        fnName += "_nocache";
    }
    if constexpr (std::is_same_v<CopyOpType, hivm::LoadOp> ||
                  std::is_same_v<CopyOpType, hivm::StoreOp>) {
      if (op.getL2CacheModeAttr()) {
        auto module = op->template getParentOfType<ModuleOp>();
        if (!hacc::utils::supportsDmaL2CacheControl(module))
          return op.emitOpError("target does not support DMA L2 cache control");
        if constexpr (std::is_same_v<CopyOpType, hivm::StoreOp>)
          fnName += "_with_cache";
      }
    }

    int maxOpRank = cast<OpWithLibraryFunction>(op.getOperation())
                        .getOpLibraryMaxRank()
                        .value();
    if (rank <= maxOpRank) {
      // Directly create library calls when doing 1d/2d/3d copy.
      replaceWithLibCall(rewriter, op, fnName,
                         getLibraryCallOperands(rewriter, op), {});
    } else {
      SmallVector<Value> reducedVals = reduceMemrefsToNestedFor(
          rewriter, op.getLoc(), {op.getSrc(), op.getDst()}, 0,
          rank - maxOpRank);

      rewriter.setInsertionPointAfter(
          reducedVals[reducedVals.size() - 1].getDefiningOp());

      appendExtraOperands(rewriter, op, reducedVals);

      ModuleOp mod = op->template getParentOfType<ModuleOp>();
      createLibCall(rewriter, op, mod, fnName, reducedVals, {});

      rewriter.eraseOp(op);
    }

    return success();
  }

private:
  bool isCopyToCbuf(CopyOpType op) const {
    auto dstMemSpaceAttr =
        cast<MemRefType>(op.getDst().getType()).getMemorySpace();
    auto dstAddrSpace =
        dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr).getAddressSpace();
    if (dstAddrSpace == AddressSpace::L1) {
      // Load GM->L1, only support 1D with continuous stride
      // TODO: support 1,2,3d load and relax the limitation
      MemRefType mem = dyn_cast<MemRefType>(op.getSrc().getType());
      assert((mem.getRank() == 1) &&
             "when Load GM->L1, only support 1D with continuous stride");
      return true;
    }
    return false;
  }

  void calculatePaddingNum(PatternRewriter &rewriter, hivm::LoadOp op,
                           SmallVector<Value> &inputOperands) const {
    auto srcMemSpaceAttr =
        cast<MemRefType>(op.getSrc().getType()).getMemorySpace();
    auto dstMemSpaceAttr =
        cast<MemRefType>(op.getDst().getType()).getMemorySpace();
    auto srcAddrSpace =
        dyn_cast<AddressSpaceAttr>(srcMemSpaceAttr).getAddressSpace();
    auto dstAddrSpace =
        dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr).getAddressSpace();
    if (srcAddrSpace != AddressSpace::GM || dstAddrSpace != AddressSpace::UB) {
      return;
    }

    // calculate left padding num
    Value leftPaddingNum =
        op.getLeftPaddingNum()
            ? op.getLeftPaddingNum()
            : rewriter.create<arith::ConstantIndexOp>(op->getLoc(), 0)
                  .getResult();
    inputOperands.push_back(leftPaddingNum);
    if (op.isSpanPaddedLoad())
      inputOperands.push_back(op.getRightPaddingNum());
  }
  void addPadOperands(PatternRewriter &rewriter, CopyOpType op,
                      SmallVector<Value> &inputOperands,
                      std::pair<bool, bool> pad) const {
    if (pad.first) {
      Value padMode;
      if (op.getPadMode()) {
        padMode = this->constantI32(
            rewriter, op->getLoc(),
            static_cast<uint32_t>(op.getPadModeAttr().getPadmode()));
      } else {
        padMode = this->constantI32(rewriter, op->getLoc(), 0);
      }
      inputOperands.push_back(padMode);
    }
    if (!pad.second)
      return;
    Value padValue;
    if (op.getPadValue()) {
      padValue = op.getPadValue();
      Type elemType = getElementTypeOrSelf(op.getSrc().getType());
      if (
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
          isa<HiFloat8Type>(elemType) ||
#endif
          isa<Float8E4M3FNType>(elemType) || isa<Float8E5M2Type>(elemType)) {
        // The library takes an FP8 pad value in an f32 bit carrier
        // (PadValueType<float8_*>::type == float, handed verbatim to
        // set_mov_pad_val) for the span and the default anchor alike, so move
        // the FP8 byte into the low bits of that carrier in both cases. Do not
        // numerically extend it, and do not replace it with zero: that would
        // silently turn every requested pad value into 0.0.
        Value byte = rewriter.create<arith::BitcastOp>(
            op.getLoc(), rewriter.getIntegerType(8), padValue);
        Value bits = rewriter.create<arith::ExtUIOp>(
            op.getLoc(), rewriter.getI32Type(), byte);
        padValue = rewriter.create<arith::BitcastOp>(
            op.getLoc(), rewriter.getF32Type(), bits);
      }
    } else {
      Type elemType = getElementTypeOrSelf(op.getSrc().getType());
      padValue =
          llvm::TypeSwitch<Type, Value>(elemType)
              .Case([&](IntegerType intType) {
                // TODO: fix to use int type after support uint op
                auto width = cast<mlir::IntegerType>(intType).getWidth();
                return this->constant(rewriter, op.getLoc(), 0,
                                      rewriter.getIntegerType(width));
              })
              .Case([&](FloatType floatType) {
                if (
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
                    isa<HiFloat8Type>(floatType) ||
#endif
                    isa<Float8E4M3FNType>(floatType) ||
                    isa<Float8E5M2Type>(floatType)) {
                  auto constantOp = rewriter.create<arith::ConstantOp>(
                      op.getLoc(),
                      rewriter.getFloatAttr(rewriter.getF32Type(), 0.0));
                  return constantOp.getResult();
                } else {
                  auto constantOp = rewriter.create<arith::ConstantOp>(
                      op.getLoc(), rewriter.getFloatAttr(floatType, 0.0));
                  return constantOp.getResult();
                }
              })
              .Default([](Type) {
                llvm::report_fatal_error("Unsupported type of pad value!");
                return Value{};
              });
    }
    inputOperands.push_back(padValue);

    if constexpr (std::is_same_v<CopyOpType, hivm::LoadOp>) {
      calculatePaddingNum(rewriter, op, inputOperands);
    }
  }

  void addEvictionOperands(PatternRewriter &rewriter, CopyOpType op,
                           SmallVector<Value> &inputOperands) const {
    if (auto mode = op.getL2CacheMode()) {
      inputOperands.push_back(this->constantI32(rewriter, op.getLoc(),
                                                static_cast<uint32_t>(*mode)));
      return;
    }
    hivm::EvictionPolicy policy = hivm::EvictionPolicy::EvictFirst;

    if (auto evictAttr = op.getEvictionPolicyAttr()) {
      policy = evictAttr.getPolicy();
      if (!EvictionPolicyMap.contains(policy)) {
        op->emitWarning() << "Only support EvictFirst & EvictLast Policy for "
                             "now, fallback to EvictFirst instead.\n";
        policy = hivm::EvictionPolicy::EvictFirst;
      }
    }

    Value evictionPolicy =
        this->constantI32(rewriter, op->getLoc(), EvictionPolicyMap.at(policy));
    inputOperands.push_back(evictionPolicy);
  }

  void appendExtraOperands(PatternRewriter &rewriter, CopyOpType op,
                           SmallVector<Value> &inputOperands) const {
    if constexpr (std::is_same_v<CopyOpType, hivm::CopyOp> ||
                  std::is_same_v<CopyOpType, hivm::LoadOp>) {
      auto dstMemSpaceAttr =
          cast<MemRefType>(op.getDst().getType()).getMemorySpace();
      auto dstAddrSpace =
          dyn_cast<AddressSpaceAttr>(dstMemSpaceAttr).getAddressSpace();
      auto srcMemSpaceAttr =
          cast<MemRefType>(op.getSrc().getType()).getMemorySpace();
      auto srcAddrSpace =
          dyn_cast<AddressSpaceAttr>(srcMemSpaceAttr).getAddressSpace();
      auto iter = kSrcDstNeedPading.find({srcAddrSpace, dstAddrSpace});
      if (iter != kSrcDstNeedPading.end()) {
        addPadOperands(rewriter, op, inputOperands, iter->second);
      }
      if constexpr (std::is_same_v<CopyOpType, hivm::LoadOp>) {
        addEvictionOperands(rewriter, op, inputOperands);
        if (op.isSpanPaddedLoad()) {
          uint32_t axes = 0;
          if (auto attr = op.getBroadcastAxesAttr())
            for (int64_t axis : attr.asArrayRef())
              axes |= 1u << axis;
          inputOperands.push_back(
              this->constantI32(rewriter, op.getLoc(), axes));
        }
      }
    }
    if constexpr (std::is_same_v<CopyOpType, hivm::StoreOp>) {
      // adding atomic kind attr
      // choose 0 to represent that
      // the atomickind args is null
      // As the hivm.copy not only comes from hfusion.store
      // we need to check if hivm.copy has attr too
      Value atomicKind = this->constantI32(rewriter, op->getLoc(),
                                           (int64_t)hivm::AtomicKind::NONE);
      if (op.getAtomicKind()) {
        atomicKind = this->constantI32(
            rewriter, op->getLoc(),
            static_cast<uint32_t>(op.getAtomicKind().value()));
      }
      inputOperands.push_back(atomicKind);
      if (auto mode = op.getL2CacheMode())
        inputOperands.push_back(this->constantI32(
            rewriter, op.getLoc(), static_cast<uint32_t>(*mode)));
    }
  }

  // Remove compile warning: 'hides overloaded virtual function'.
  using MultiDimOpToLibraryCallPattern<CopyOpType>::getLibraryCallOperands;

  /// Copyop need special treatment due to the need to convert PadMode attribute
  /// into a operand
  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    CopyOpType copyOp = cast<CopyOpType>(op);
    SmallVector<Value> inputOperands;
    inputOperands = {copyOp.getSrc(), copyOp.getDst()};
    appendExtraOperands(rewriter, copyOp, inputOperands);
    return inputOperands;
  }
};

class FlipOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VFlipOp> {
public:
  explicit FlipOpToLibraryCallPattern(MLIRContext *context,
                                      PatternBenefit benefit = 1,
                                      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VFlipOp>(context, benefit,
                                                      generatedNames) {}
  LogicalResult matchAndRewrite(hivm::VFlipOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    MemRefType srcVecType = cast<MemRefType>(op.getSrc().getType());
    uint64_t rank = static_cast<uint64_t>(srcVecType.getRank());
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    SmallVector<Value> operands = {op.getSrc(), op.getDst()};
    auto axisRange = llvm::seq<int>(0, rank);
    std::set<int> reducedAxes(axisRange.begin(), axisRange.end());
    auto flipAxis = op.getFlipAxis();
    reducedAxes.erase(static_cast<int>(flipAxis));

    if (!reducedAxes.empty()) {
      operands = reduceMemrefsToNestedForUsingAxes(rewriter, op.getLoc(),
                                                   operands, reducedAxes);
      rewriter.setInsertionPointAfter(operands.back().getDefiningOp());
    }

    replaceWithLibCall(rewriter, op, fnName, operands, {});

    return success();
  }
};

void createDummyBuffer(PatternRewriter &rewriter, Operation *op,
                       SmallVector<Value> &inputOperands) {
  MemRefType srcVecType = cast<MemRefType>(op->getOpOperand(0).get().getType());
  Type elemType = srcVecType.getElementType();
  SmallVector<int64_t> shape = {0};
  StridedLayoutAttr layout = {};
  Type zeroMemrefType =
      MemRefType::get(shape, elemType, layout, srcVecType.getMemorySpace());
  Value zeroConstant = rewriter.create<arith::ConstantOp>(
      op->getLoc(), rewriter.getI64IntegerAttr(0));
  Value tmpBuf = rewriter.create<hivm::PointerCastOp>(
      op->getLoc(), zeroMemrefType, zeroConstant);
  inputOperands.push_back(tmpBuf);
}

template <typename HIVMVectorOp>
class VectorOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<HIVMVectorOp> {
public:
  explicit VectorOpToLibraryCallPattern(MLIRContext *context,
                                        PatternBenefit benefit = 1,
                                        ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<HIVMVectorOp>(context, benefit,
                                                     generatedNames) {}

  LogicalResult matchAndRewrite(HIVMVectorOp op,
                                PatternRewriter &rewriter) const override {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    int64_t rank = op.getNumLoops();
    int maxOpRank = cast<OpWithLibraryFunction>(op.getOperation())
                        .getOpLibraryMaxRank()
                        .value();
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    if (rank <= maxOpRank) {
      auto operandVec = this->getLibraryCallOperands(rewriter, op);
      // Directly create library calls when doing 1d/2d/3d/4d vector ops.
      replaceWithLibCall(rewriter, op, fnName, operandVec, {});
      return success();
    }
    SmallVector<Value> reducedVals = reduceMemrefsToNestedFor(
        rewriter, op.getLoc(),
        this->getLibraryCallOperands(rewriter, op,
                                     /*includeExtraBuffer=*/false),
        0, rank - maxOpRank);

    // the 'dst' of an elementwise op must be a memref value
    rewriter.setInsertionPointAfter(
        reducedVals[reducedVals.size() - 1].getDefiningOp());

    if (auto opWithExtraBuffer =
            dyn_cast<ExtraBufferOpInterface>(op.getOperation())) {
      auto extraBuffers = opWithExtraBuffer.getExtraBuffers();
      reducedVals.insert(reducedVals.end(), extraBuffers.begin(),
                         extraBuffers.end());
      if (extraBuffers.size() == 0) {
        if constexpr (isElementwiseOp()) {
          // tmp_buf is required in the elementwise scene op library.
          createDummyBuffer(rewriter, op, reducedVals);
        }
      }
    }

    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    createLibCall(rewriter, op, mod, fnName, reducedVals, {});
    rewriter.eraseOp(op);
    return success();
  }

protected:
  static constexpr bool isElementwiseOp() {
    if constexpr (std::is_same<HIVMVectorOp, hivm::VAddOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VMulOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VSubOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VDivOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VMaxOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VMinOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VOrOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VAndOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VXorOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VExpOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VAbsOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VLnOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VReluOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VRsqrtOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VSqrtOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VRecOp>::value ||
                  std::is_same<HIVMVectorOp, hivm::VNotOp>::value) {
      return true;
    }
    return false;
  }

  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    SmallVector<Value> inputOperands =
        MultiDimOpToLibraryCallPattern<HIVMVectorOp>::getLibraryCallOperands(
            rewriter, op, includeExtraBuffer);
    if (!includeExtraBuffer) {
      return inputOperands;
    }

    if constexpr (isElementwiseOp()) {
      auto hivmVectorOp = cast<HIVMVectorOp>(op);
      std::optional<int64_t> bufSizeMaybe = hivmVectorOp.getExtraBufferSize();
      if (!bufSizeMaybe) {
        // tmp_buf is required in the elementwise scene op library.
        createDummyBuffer(rewriter, op, inputOperands);
      }
    }
    return inputOperands;
  }
};

class VGatherOpToLibraryCallPattern
    : public VectorOpToLibraryCallPattern<hivm::VGatherOp> {
public:
  using VectorOpToLibraryCallPattern::VectorOpToLibraryCallPattern;

private:
  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    auto gatherOp = cast<hivm::VGatherOp>(op);
    SmallVector<Value> operands =
        VectorOpToLibraryCallPattern<hivm::VGatherOp>::getLibraryCallOperands(
            rewriter, op, includeExtraBuffer);
    // All gather operations pass the axis as a runtime operand for the SIMT
    // template.
    int64_t axis = cast<ShapedType>(gatherOp.getSrc().getType()).getRank() - 1;
    auto axisAttr = gatherOp.getGatherAxis();
    if (axisAttr.has_value() && static_cast<int64_t>(*axisAttr) != -1) {
      axis = static_cast<int64_t>(*axisAttr);
    }
    Value axisVal =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), axis, 32);
    operands.push_back(axisVal);
    return operands;
  }
};

class VArangeOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VArangeOp> {
public:
  explicit VArangeOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VArangeOp>(context, benefit,
                                                        generatedNames) {}

  LogicalResult matchAndRewrite(hivm::VArangeOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    int64_t rank = op.getNumLoops();
    int maxOpRank = cast<OpWithLibraryFunction>(op.getOperation())
                        .getOpLibraryMaxRank()
                        .value();
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    if (rank <= maxOpRank) {
      auto operandVec = this->getLibraryCallOperands(rewriter, op);
      if (!op.getOffset()) {
        Value ArangeOffset =
            rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
        operandVec.insert(operandVec.begin() + 1, ArangeOffset);
      }
      // Directly create library calls when doing 1d/2d/3d/4d vector ops.
      replaceWithLibCall(rewriter, op, fnName,
                         this->getLibraryCallOperands(rewriter, op), {});
    } else {
      // All subsequent ops need to be reconstructed to first complete the
      // external throw and then call getLibraryCallOperands.
      SmallVector<Value> reducedVals = reduceMemrefsToNestedFor(
          rewriter, op.getLoc(),
          this->getLibraryCallOperands(rewriter, op,
                                       /*includeExtraBuffer=*/false),
          0, rank - maxOpRank);

      memref::SubViewOp subViewOp =
          llvm::dyn_cast<memref::SubViewOp>(reducedVals[0].getDefiningOp());
      // Only 1 subview for VArangeOp
      assert(subViewOp != nullptr && "SubViewOp not found!");
      rewriter.setInsertionPointAfter(subViewOp);

      // subviewOp's offset = offset + arg1 * stride1 + arg2 * stride2 + ...
      Value subViewArrangeOffset;
      if (op.getOffset())
        subViewArrangeOffset = reducedVals[1];
      else
        subViewArrangeOffset =
            rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);

      auto subviewOffsets = subViewOp.getOffsets();
      ValueRange arangeOpStrides = op.getStrides();

      // calculate the offset for subviewOp
      int numOfReducedRank = 0;
      for (const auto &subviewOffset : subviewOffsets) {
        auto step = rewriter.create<arith::MulIOp>(
            op.getLoc(), subviewOffset, arangeOpStrides[numOfReducedRank]);
        subViewArrangeOffset = rewriter.create<arith::AddIOp>(
            op.getLoc(), subViewArrangeOffset, step);
        numOfReducedRank++;
      }

      // insert or change the offset of subviewOp
      if (op.getOffset())
        reducedVals[1] = subViewArrangeOffset;
      else
        reducedVals.insert(reducedVals.begin() + 1, subViewArrangeOffset);

      // remove unnecessary strides
      for (; numOfReducedRank > 0; numOfReducedRank--)
        reducedVals.erase(reducedVals.begin() +
                          2); // the first 2 elements of strides are unused

      ModuleOp mod = op->template getParentOfType<ModuleOp>();
      createLibCall(rewriter, op, mod, fnName, reducedVals, {});

      rewriter.eraseOp(op);
    }

    return success();
  }
};

class VCastOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VCastOp> {
public:
  explicit VCastOpToLibraryCallPattern(MLIRContext *context,
                                       PatternBenefit benefit = 1,
                                       ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VCastOp>(context, benefit,
                                                      generatedNames) {}

  LogicalResult matchAndRewrite(hivm::VCastOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    MemRefType srcType = cast<MemRefType>(op.getSingleSrc().getType());
    int64_t rank = srcType.getRank();
    int maxOpRank = cast<OpWithLibraryFunction>(op.getOperation())
                        .getOpLibraryMaxRank()
                        .value();
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);

    if (rank <= maxOpRank) {
      // Directly create library calls when doing 1d/2d/3d/4d cast ops.
      replaceWithLibCall(rewriter, op, fnName,
                         this->getLibraryCallOperands(rewriter, op), {});
    } else {
      SmallVector<Value> reducedVals = reduceMemrefsToNestedFor(
          rewriter, op.getLoc(), {op.getSingleSrc(), op.getSingleDst()}, 0,
          rank - maxOpRank);
      rewriter.setInsertionPointAfter(
          reducedVals[reducedVals.size() - 1].getDefiningOp());

      auto tempBuffer = op.getTempBuffer();
      if (tempBuffer) {
        reducedVals.push_back(tempBuffer);
      }

      appendExtraOperands(rewriter, op, reducedVals);

      ModuleOp mod = op->template getParentOfType<ModuleOp>();
      createLibCall(rewriter, op, mod, fnName, reducedVals, {});

      rewriter.eraseOp(op);
    }

    return success();
  }

private:
  void appendExtraOperands(PatternRewriter &rewriter, hivm::VCastOp op,
                           SmallVector<Value> &inputOperands) const {
    Value roundNum = constantI32(rewriter, op->getLoc(),
                                 static_cast<uint32_t>(op.getRoundMode()));
    inputOperands.push_back(roundNum);
  }

  // Remove compile warning: 'hides overloaded virtual function'.
  using MultiDimOpToLibraryCallPattern::getLibraryCallOperands;

  // Castop need special treatment due to the need to convert PadMode attribute
  // into a operand passed into func. Also update inputOperands with operands.
  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    auto vCastOp = cast<hivm::VCastOp>(op);
    SmallVector<Value> inputOperands =
        MultiDimOpToLibraryCallPattern::getLibraryCallOperands(rewriter,
                                                               vCastOp);
    appendExtraOperands(rewriter, vCastOp, inputOperands);
    return inputOperands;
  }
};

class BrcOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VBrcOp> {
public:
  explicit BrcOpToLibraryCallPattern(MLIRContext *context,
                                     bool isAligned = false,
                                     PatternBenefit benefit = 1,
                                     ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VBrcOp>(context, benefit,
                                                     generatedNames) {
    isOpsAligned_ = isAligned;
  }

  LogicalResult matchAndRewrite(hivm::VBrcOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    Type srcType = op.getSrc().getType();
    MemRefType dstVecType = cast<MemRefType>(op.getDst().getType());
    int rank = dstVecType.getRank();
    int maxLibraryRank =
        cast<OpWithLibraryFunction>(op.getOperation()).inferOpLibraryMaxRank();
    int exceedRank = rank - maxLibraryRank;
    int rankRangeShift = 0;
    int rankRangeEnd = exceedRank;
    int broadcastDim = 0;
    bool isMidAxisExceed = false;

    // Update the variable if broadcast source is high-dim memref
    if (!isScalarLike(srcType)) {
      assert(op.getBroadcastDims().size() == 1 &&
             "broadcast dimensions array is not decomposed yet.");
      broadcastDim = op.getBroadcastDims()[0];
      AxisKind axisKind = utils::getAxisKind(broadcastDim, rank);
      if (axisKind == AxisKind::FIRST)
        // Not to outline to first axis
        rankRangeShift = 1;
      if (axisKind == AxisKind::MIDDLE && exceedRank >= broadcastDim) {
        // Inner loop creation is needed
        isMidAxisExceed = true;
        rankRangeEnd = broadcastDim;
      }
    }

    // TODO: Add legalize fp8 pass
    //  modify if src if fp8
    auto BitCastFp8 = [&op, &rewriter](Value &val) {
      rewriter.setInsertionPoint(op);
      auto I8Ty = rewriter.getIntegerType(8);
      return rewriter.create<arith::BitcastOp>(val.getLoc(), I8Ty, val);
    };
    auto src = op.getOperand(0);
    if (
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
        isa<HiFloat8Type>(src.getType()) ||
#endif
        src.getType().isFloat8E4M3FN() || src.getType().isFloat8E5M2())
      op->setOperand(0, BitCastFp8(src));
    // TODO: Unify the logic with deduceAlignmentForDPSInitOperand
    AlignKind alignKind =
        isBrcOpAligned(op, broadcastDim, dstVecType.getRank());
    std::string libFnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(isOpsAligned_ &&
                                  alignKind == AlignKind::ALIGN);

    // replace without nested loop creation
    if (exceedRank <= 0) {
      replaceWithLibCall(rewriter, op, libFnName,
                         getLibraryCallOperands(rewriter, op), {});
      return success();
    }

    // replace with nested loop creation
    SmallVector<Value> reducedVals;
    reducedVals = reduceMemrefsToNestedFor(
        rewriter, op.getLoc(), {op.getSrc(), op.getDst()}, rankRangeShift,
        rankRangeEnd + rankRangeShift);
    if (isMidAxisExceed) {
      // replace with second (inner) nested loop creation. It happens when the
      // broadcasted middle axis dimension exceeds the highest dimension
      // supported by the library.
      rewriter.setInsertionPointAfter(reducedVals.back().getDefiningOp());
      reducedVals = reduceMemrefsToNestedFor(rewriter, op.getLoc(), reducedVals,
                                             1, exceedRank - rankRangeEnd + 1);
    }

    rewriter.setInsertionPointAfter(reducedVals.back().getDefiningOp());
    auto tempBuffer = op.getTempBuffer();
    if (tempBuffer) {
      reducedVals.push_back(tempBuffer);
    }

    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    createLibCall(rewriter, op, mod, libFnName, reducedVals, {});
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool isOpsAligned_{false};
};

class ReduceOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VReduceOp> {
public:
  explicit ReduceOpToLibraryCallPattern(MLIRContext *context,
                                        PatternBenefit benefit = 1,
                                        ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VReduceOp>(context, benefit,
                                                        generatedNames) {}

  LogicalResult matchAndRewrite(hivm::VReduceOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    MemRefType srcVecType = cast<MemRefType>(op.getSrc().getType());
    int rank = srcVecType.getRank();

    llvm::ArrayRef<int64_t> reduceDims = op.getReduceDims();
    if (reduceDims.size() > 1) {
      return op.emitError("reduce dimensions array is not decomposed yet");
    }

    int reduceIdx = reduceDims[0];
    bool firstAxis = (reduceIdx == 0);
    bool lastAxis = (reduceIdx == rank - 1);
    bool midAxis = !firstAxis && !lastAxis;

    int reducedRank = rank;
    SmallVector<Value> convertedVals;
    SmallVector<Value> memrefValsMaybe = {op.getSrc(), op.getDstValue()};
    auto arith = op.getArithAttr();
    if (op.isWithIndex(arith.getReduceOp())) {
      memrefValsMaybe.push_back(op.getDstIndex());
      // tie_break_left attribute is required for reduce_with_index
      std::optional<bool> maybeTieBreakLeft = op.getTieBreakLeft();
      if (!maybeTieBreakLeft.has_value()) {
        return op.emitError("tie_break_left is not defined");
      }
    }

    if (midAxis) {
      convertedVals = reduceMemrefsToNestedFor(rewriter, op.getLoc(),
                                               memrefValsMaybe, 0, reduceIdx);
      reducedRank = reducedRank - reduceIdx;
      if (reducedRank > 3) {
        return op.emitError("Unsupported reduce template.");
      }
    } else if (firstAxis && rank > 3) {
      convertedVals = reduceMemrefsToNestedFor(rewriter, op.getLoc(),
                                               memrefValsMaybe, 1, rank - 2);
      reducedRank = 3;
    } else if (lastAxis && rank > 2) {
      convertedVals = reduceMemrefsToNestedFor(rewriter, op.getLoc(),
                                               memrefValsMaybe, 0, rank - 2);
      reducedRank = 2;
    }

    if (reducedRank == rank) {
      std::string libFnName =
          cast<OpWithLibraryFunction>(op.getOperation())
              .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
      SmallVector<Value> operands = getLibraryCallOperands(rewriter, op);
      replaceWithLibCall(rewriter, op, libFnName, operands, {});
      return success();
    }

    rewriter.setInsertionPointAfter(
        convertedVals[convertedVals.size() - 1].getDefiningOp());
    std::string libFnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);

    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (hacc::utils::isRegBasedArch(moduleOp)) {
      // no need tmp_buf in reg-based reduce op library
    } else if (auto tempBuffer = op.getTempBuffer()) {
      convertedVals.push_back(tempBuffer);
    } else {
      // tmp_buf is required in the mem-based reduce scene op library.
      createDummyBuffer(rewriter, op, convertedVals);
    }

    if (failed(appendInitValue(rewriter, op, convertedVals)))
      return failure();

    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    createLibCall(rewriter, op, mod, libFnName, convertedVals, {});
    rewriter.eraseOp(op);

    return success();
  }

private:
  LogicalResult appendInitValue(PatternRewriter &rewriter, hivm::VReduceOp op,
                                SmallVector<Value> &v) const {
    Attribute init = op.getInit();
    if (!init) {
      return op.emitError("failed to calculate init value");
    }

    if (auto initInt = dyn_cast_or_null<IntegerAttr>(init)) {
      v.push_back(rewriter.create<arith::ConstantOp>(op.getLoc(), initInt));
    } else if (auto initFloat = dyn_cast_or_null<FloatAttr>(init)) {
      v.push_back(rewriter.create<arith::ConstantOp>(op.getLoc(), initFloat));
    } else {
      return op.emitError(
          "invalid init value type. this is an implementation error.");
    }

    return success();
  }

  // Remove compile warning: 'hides overloaded virtual function'.
  using MultiDimOpToLibraryCallPattern::getLibraryCallOperands;

  // Reduceop need special treatment due to the op library requires initvalue to
  // initialize the tmp buffer.
  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    hivm::VReduceOp reduceOp = cast<hivm::VReduceOp>(op);
    SmallVector<Value> inputOperands =
        MultiDimOpToLibraryCallPattern::getLibraryCallOperands(rewriter,
                                                               reduceOp);

    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (hacc::utils::isRegBasedArch(moduleOp)) {
      // no need tmp_buf in reg-based reduce op library
    } else {
      auto bufSizeMaybe = getExtraBufferSizeForReduceOp(
          op, mlir::hivm::util::BufferSizeUnit::ELEMENT);
      if (!bufSizeMaybe) {
        // tmp_buf is required in the mem-based reduce scene op library.
        createDummyBuffer(rewriter, op, inputOperands);
      }
    }

    if (failed(appendInitValue(rewriter, reduceOp, inputOperands)))
      return {};
    return inputOperands;
  }
};

class TransposeOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VTransposeOp> {
public:
  explicit TransposeOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VTransposeOp>(context, benefit,
                                                           generatedNames) {}

  LogicalResult matchAndRewrite(hivm::VTransposeOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    auto src = op.getSrc();
    auto dst = op.getDst();
    ModuleOp mod = op->getParentOfType<ModuleOp>();
    auto libCallName = cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    auto perm = op.getPermutation();
    auto dim =
        cast<OpWithLibraryFunction>(op.getOperation()).inferOpLibraryMaxRank();
    if (static_cast<int>(perm.size()) == dim) {
      SmallVector<Value> operands = getLibraryCallOperands(rewriter, op);
      createLibCall(rewriter, op, mod, libCallName, operands, {});
      rewriter.eraseOp(op);
      return success();
    }

    // Reduced axes would be used to create forOp.
    auto axes = getReducedAxes(perm, dim);
    SmallVector<Value> operands = reduceMemrefsToNestedForUsingAxes(
        rewriter, op.getLoc(), {src, dst}, axes);

    rewriter.setInsertionPointAfter(
        operands[operands.size() - 1].getDefiningOp());

    auto tempBuffer = op.getTempBuffer();
    if (tempBuffer) {
      operands.push_back(tempBuffer);
    }

    createLibCall(rewriter, op, mod, libCallName, operands, {});
    rewriter.eraseOp(op);
    return success();
  }

private:
  /// The reduces axes would be used to create forOp.
  std::set<int> getReducedAxes(ArrayRef<int64_t> permutation,
                               size_t maxRank) const {
    std::set<int> res;

    const auto rank = static_cast<int>(permutation.size());
    for (int idx : permutation) {
      if (idx == permutation[idx] && idx != rank - 1) {
        res.insert(idx);
      }
    }
    SmallVector<int64_t> transposeAxes =
        hivm::util::getTransposeAxes(permutation);
    assert(!transposeAxes.empty() && "transposeAxes shouldn't be empty.");
    assert(transposeAxes.size() == 2 &&
           "Vtranspose only support two axes transpose.");

    if (hivm::util::isTransposeWithLastAxis(permutation) &&
        !hivm::util::isTransposeAdjacentAxes(transposeAxes) &&
        permutation.size() > maxRank) {
      // if permutation = [0, 4, 2, 3, 1], we need to throw out axes 0, 2, and
      // call transpose 3d lib
      const int lastSecondAxis = static_cast<int>(permutation.size()) - 2;
      res.erase(lastSecondAxis);
    }
    return res;
  }
};

class VInterleaveOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VInterleaveOp> {
public:
  explicit VInterleaveOpToLibraryCallPattern(
      MLIRContext *context, PatternBenefit benefit = 1,
      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VInterleaveOp>(context, benefit,
                                                            generatedNames) {}
  LogicalResult matchAndRewrite(hivm::VInterleaveOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");
    int64_t rank = op.getNumLoops();
    int maxOpRank = cast<OpWithLibraryFunction>(op.getOperation())
                        .getOpLibraryMaxRank()
                        .value();
    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    if (rank <= maxOpRank) {
      // Directly create library calls when doing 1d interleave op.
      replaceWithLibCall(rewriter, op, fnName,
                         this->getLibraryCallOperands(rewriter, op), {});
    } else {
      // TODO: currently the interleave dim can only be last dimension and
      // support any dim after add interleave dim for interleave op
      SmallVector<Value> reducedVals = reduceMemrefsToNestedFor(
          rewriter, op.getLoc(), {op.getSrc()[0], op.getSrc()[1], op.getDst()},
          0, rank - maxOpRank);

      rewriter.setInsertionPointAfter(
          reducedVals[reducedVals.size() - 1].getDefiningOp());

      auto tempBuffer = op.getTempBuffer();
      if (tempBuffer) {
        reducedVals.push_back(tempBuffer);
      }

      ModuleOp mod = op->template getParentOfType<ModuleOp>();
      createLibCall(rewriter, op, mod, fnName, reducedVals, {});
      rewriter.eraseOp(op);
    }
    return success();
  }
};

template <typename OpTy>
struct UBSortOpToLibraryCallPattern : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> operands(op->getOperands());
    bool isHalf = getElementTypeOrSelf(operands.front().getType()).isF16();
    const char *name;
    if constexpr (std::is_same_v<OpTy, hivm::MergeSortOp>) {
      name = isHalf ? "mergesort_1d_half" : "mergesort_1d_float";
      operands.push_back(rewriter.create<arith::ConstantIntOp>(
          op.getLoc(), op.getRunSize(), 64));
    } else if constexpr (std::is_same_v<OpTy, hivm::VBS32Op>) {
      name = isHalf ? "vbs_1d_half" : "vbs_1d_float";
    } else {
      name = isHalf ? "sort_pairs_1d_half" : "sort_pairs_1d_float";
    }
    replaceWithLibCall(rewriter, op, name, operands, {});
    return success();
  }
};

class SortOpToLibraryCallPattern
    : public MultiDimOpToLibraryCallPattern<hivm::VSortOp> {
public:
  explicit SortOpToLibraryCallPattern(MLIRContext *context,
                                      PatternBenefit benefit = 1,
                                      ArrayRef<StringRef> generatedNames = {})
      : MultiDimOpToLibraryCallPattern<hivm::VSortOp>(context, benefit,
                                                      generatedNames) {}
  LogicalResult matchAndRewrite(hivm::VSortOp op,
                                PatternRewriter &rewriter) const final {
    assert(op.hasPureBufferSemantics() &&
           "Operating on tensor, please bufferize.");

    std::string fnName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);

    replaceWithLibCall(rewriter, op, fnName,
                       this->getLibraryCallOperands(rewriter, op), {});
    return success();
  }

private:
  void appendExtraOperands(PatternRewriter &rewriter, hivm::VSortOp op,
                           SmallVector<Value> &inputOperands) const {
    auto descending = op.getDescending();
    Value descendingInt = rewriter.create<arith::ConstantOp>(
        op->getLoc(), rewriter.getI8IntegerAttr(descending));
    inputOperands.push_back(descendingInt);
  }

  // Sortop need special treatment due to the op library requires initvalue
  // to
  // initialize the tmp buffer.
  SmallVector<Value>
  getLibraryCallOperands(PatternRewriter &rewriter, Operation *op,
                         bool includeExtraBuffer = true) const override {
    auto vsortOp = cast<hivm::VSortOp>(op);
    SmallVector<Value> inputOperands =
        MultiDimOpToLibraryCallPattern::getLibraryCallOperands(rewriter,
                                                               vsortOp);
    appendExtraOperands(rewriter, vsortOp, inputOperands);

    return inputOperands;
  }
};

class DebugOpToLibraryCallPattern : public OpRewritePattern<hivm::DebugOp> {
  using OpRewritePattern<hivm::DebugOp>::OpRewritePattern;

  static constexpr llvm::StringLiteral HIVMDebugTypePrint = "print";
  [[maybe_unused]] static constexpr llvm::StringLiteral HIVMDebugTypeAssert =
      "assert";
  inline static int prefixNumber = 0;

  LogicalResult matchAndRewrite(hivm::DebugOp op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> funcOperands;

    // Convert the prefix attribute to two arguments of the called func
    StringAttr prefixAttr = op.getPrefixAttr();
    auto prefixStrName = "_debug_prefix_" + std::to_string(prefixNumber++);
    auto prefixValue =
        LLVM::createGlobalString(op.getLoc(), rewriter, prefixStrName,
                                 prefixAttr.strref(), LLVM::Linkage::Private);
    auto ctx = op->getContext();
    auto prefixLenType = IntegerType::get(ctx, 64);
    auto prefixLenValue = rewriter.create<LLVM::ConstantOp>(
        op.getLoc(), prefixLenType,
        rewriter.getI64IntegerAttr(prefixAttr.size()));
    funcOperands.push_back(prefixValue);
    funcOperands.push_back(prefixLenValue);

    // Add DebugOp's (non-attr) arguments
    auto operands = op->getOperands();
    for (auto val : operands) {
      funcOperands.push_back(val);
    }

    // dispatch to different lib calls for assert/print
    std::string libCallName =
        cast<OpWithLibraryFunction>(op.getOperation())
            .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    if (op.getDebugtype() == HIVMDebugTypePrint) {
      // Convert the hex attr to an argument of the print lib call
      auto hexBool = op.getHex();
      Value hexInt = rewriter.create<arith::ConstantOp>(
          op->getLoc(), rewriter.getI8IntegerAttr(hexBool));
      funcOperands.push_back(hexInt);
    }

    // create the library call and modify the corresponding funcOp's
    // TFuncCoreType
    ModuleOp moduleOp = op->template getParentOfType<ModuleOp>();
    func::CallOp callOp =
        createLibCall(rewriter, op, moduleOp, libCallName, funcOperands, {});
    func::FuncOp funcOp =
        mlir::utils::getCalledFunction<func::FuncOp, func::CallOp>(callOp);
    /// Note: in tensor/memref case, this attribute will be copied
    /// to the outer wrapper generated by
    /// mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp
    funcOp->setAttr(mlir::hivm::TFuncCoreTypeAttr::name,
                    hivm::TFuncCoreTypeAttr::get(
                        funcOp->getContext(), hivm::TFuncCoreType::AIC_OR_AIV));

    // finally replace the debug op with lib call
    rewriter.replaceOp(op, callOp);

    return success();
  }
};

template <typename CustomOpT>
class CustomOpToLibraryCallPattern : public OpRewritePattern<CustomOpT> {
  using OpRewritePattern<CustomOpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(CustomOpT op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> libParams;
    if constexpr (std::is_same_v<CustomOpT, hivm::CustomMacroOp>) {
      libParams = op.getLibraryCallOperands(rewriter);
    } else {
      libParams.assign(op.getOperands().begin(), op.getOperands().end());
    }
    auto libCallName = cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt);
    replaceWithLibCall(rewriter, op, libCallName, libParams,
                       op.getResultTypes());
    return success();
  }
};

template <typename T>
class PlainOpToLibraryCallPattern : public OpRewritePattern<T> {
  using OpRewritePattern<T>::OpRewritePattern;
  LogicalResult matchAndRewrite(T op, PatternRewriter &rewriter) const final {
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       op->getOperands(), op->getResultTypes());
    return success();
  }
};

class TcbPoolInitOpToLibraryCallPattern
    : public OpRewritePattern<TcbPoolInitOp> {
public:
  using OpRewritePattern<TcbPoolInitOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(TcbPoolInitOp op,
                                PatternRewriter &rewriter) const final {
    auto i32 = [&](int64_t value) -> Value {
      return rewriter.create<arith::ConstantIntOp>(op.getLoc(), value, 32);
    };
    SmallVector<Value> operands{op.getMetadata(),
                                i32(op.getSlotBytes()),
                                i32(op.getSlotCount()),
                                i32(op.getSlotsPerBuffer()[0]),
                                i32(op.getSlotsPerBuffer()[1]),
                                i32(op.getSearchBegin()[0]),
                                i32(op.getSearchBegin()[1]),
                                i32(op.getSearchEnd()[0]),
                                i32(op.getSearchEnd()[1]),
                                i32(op.getFlagMask())};
    replaceWithLibCall(rewriter, op, "tcb_pool_init", operands,
                       op->getResultTypes());
    return success();
  }
};

// The pool is already planned; return its absolute byte address and flag ID.
class TcbPoolAllocOpToLibraryCallPattern
    : public OpRewritePattern<TcbPoolAllocOp> {
public:
  using OpRewritePattern<TcbPoolAllocOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(TcbPoolAllocOp op,
                                PatternRewriter &rewriter) const final {
    auto pointer = op.getPool().getDefiningOp<PointerCastOp>();
    if (!pointer || pointer.getAddrs().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "expected a planned pool pointer_cast");
    Value segment =
        rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getSegment(), 32);
    SmallVector<Value> operands{op.getMetadata(), pointer.getSingleAddr(),
                                segment};
    replaceWithLibCall(rewriter, op, "tcb_pool_alloc", operands,
                       op->getResultTypes());
    return success();
  }
};

// The pool is already planned; return its absolute byte address and flag ID.
class TcbPoolGetOpToLibraryCallPattern : public OpRewritePattern<TcbPoolGetOp> {
public:
  using OpRewritePattern<TcbPoolGetOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(TcbPoolGetOp op,
                                PatternRewriter &rewriter) const final {
    auto pointer = op.getPool().getDefiningOp<PointerCastOp>();
    if (!pointer || pointer.getAddrs().size() != 1)
      return rewriter.notifyMatchFailure(
          op, "expected a planned pool pointer_cast");
    Value segment =
        rewriter.create<arith::ConstantIntOp>(op.getLoc(), op.getSegment(), 32);
    SmallVector<Value> operands{op.getMetadata(), pointer.getSingleAddr(),
                                segment};
    replaceWithLibCall(rewriter, op, "tcb_pool_get_address", operands,
                       op->getResultTypes());
    return success();
  }
};

class TcbPoolReleaseOpToLibraryCallPattern
    : public OpRewritePattern<TcbPoolReleaseOp> {
public:
  using OpRewritePattern<TcbPoolReleaseOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(TcbPoolReleaseOp op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> operands{op.getMetadata()};
    replaceWithLibCall(rewriter, op, "tcb_pool_release", operands,
                       op->getResultTypes());
    return success();
  }
};

template <typename SyncBlockOp>
class SyncBlockOpToLibraryCallPattern : public OpRewritePattern<SyncBlockOp> {
public:
  using OpRewritePattern<SyncBlockOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SyncBlockOp op,
                                PatternRewriter &rewriter) const final {
    ModuleOp mod = op->template getParentOfType<ModuleOp>();
    std::string libCallName = op.getOpName().str();
    if (getSyncBlockLockOpOrdering(op) == SyncBlockLockOrdering::Unordered)
      libCallName += "_unordered";
    if (op->hasAttr(SyncBlockLockWithSubblockAttr::name))
      libCallName += "_with_subblock";
    createLibCall(rewriter, op, mod, libCallName, op->getOperands(), {});
    rewriter.eraseOp(op);
    return success();
  }
};

/// Rebase the byte buffer as i32, then apply the requested counter spacing.
struct CreatePBarriersLowering : OpRewritePattern<hivm::CreatePBarriersOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::CreatePBarriersOp op,
                                PatternRewriter &rewriter) const override {
    auto type = op.getBarriers().getType();
    auto zero = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
    auto baseType =
        MemRefType::get({}, type.getElementType(), MemRefLayoutAttrInterface{},
                        type.getMemorySpace());
    auto base = rewriter.create<memref::ViewOp>(
        op.getLoc(), baseType, op.getBarrierBuf(), zero, ValueRange{});
    OpFoldResult size = op.getNumBarriers();
    if (!type.isDynamicDim(0))
      size = rewriter.getIndexAttr(type.getDimSize(0));
    auto stride =
        cast<StridedLayoutAttr>(type.getLayout()).getStrides().front();
    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
        op, type, base, rewriter.getIndexAttr(0), ArrayRef<OpFoldResult>{size},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(stride)});
    return success();
  }
};

template <typename PBarrierOp>
class PBarrierOpToLibraryCallPattern : public OpRewritePattern<PBarrierOp> {
public:
  using OpRewritePattern<PBarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PBarrierOp op,
                                PatternRewriter &rewriter) const final {
    if (!hacc::utils::isAscend950(op->template getParentOfType<ModuleOp>()))
      return rewriter.notifyMatchFailure(op, "pbarrier requires Ascend950");

    SmallVector<Value> operands{op.getBarriers(), op.getIndex()};
    if constexpr (!std::is_same_v<PBarrierOp, hivm::PBarrierArriveOp>) {
      OpFoldResult threshold = op.getThreshold();
      if (auto attr = dyn_cast<Attribute>(threshold))
        operands.push_back(rewriter.create<arith::ConstantOp>(
            op.getLoc(), cast<IntegerAttr>(attr)));
      else
        operands.push_back(cast<Value>(threshold));
    }

    replaceWithLibCall(rewriter, op, op.getOpName().str(), operands,
                       op->getResultTypes());
    return success();
  }
};
template <typename OpTy>
class SIMTOpToLibraryCallPattern : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const final {
    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       op->getOperands(), {});
    return success();
  }
};

class StrideLoadOpToLibraryCallPattern
    : public OpRewritePattern<hivm::StrideLoadOp> {
public:
  using OpRewritePattern<hivm::StrideLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::StrideLoadOp op,
                                PatternRewriter &rewriter) const final {
    SmallVector<Value> operands(op->getOperands());
    Type elemType = getElementTypeOrSelf(op.getSrc().getType());
    if (elemType.isFloat8E4M3FN() || elemType.isFloat8E5M2()) {
      auto otherIndex = op.getOtherMutable().getOperandNumber();
      operands[otherIndex] = rewriter.create<arith::BitcastOp>(
          op.getLoc(), rewriter.getI8Type(), op.getOther());
    }

    replaceWithLibCall(rewriter, op,
                       cast<OpWithLibraryFunction>(op.getOperation())
                           .getOpLibraryCallName(/*isOpsAligned=*/std::nullopt),
                       operands, {});
    return success();
  }
};

void populateHIVMToStandardConversionPatternsRegBase(
    RewritePatternSet &patterns, bool isOpsAligned) {
  // clang-format off
  patterns.add<L12L0OpToLibraryCallPattern,
               L12BTOpToLibraryCallPattern,
               MmadL0OpToLibraryCallPattern,
               MmadL1OpToLibraryCallPattern,
               Conv1DL1OpToLibraryCallPattern,
               Conv2DL1OpToLibraryCallPattern,
               BatchMmadL1OpToLibraryCallPattern,
               MMmadMxL1OpToLibraryCallPattern,
               ND2NZOpToLibraryCallPattern,
               LoadMXScaleOpToLibraryCallPattern,
               NCHW2NC1HWC0OpToLibraryCallPattern,
               NCHW2C1HWNC0OpToLibraryCallPattern,
               NZ2NDOpToLibraryCallPattern,
               L12UBOpToLibraryCallPattern,
               FixpipeOpToLibraryCallPattern,
               MatmulOpToLibraryCallPattern,
               MixMatmulOpToLibraryCallPattern,
               MixGroupMatmulOpToLibraryCallPattern,
               CopyOpToLibraryCallPattern<hivm::CopyOp>,
               CopyOpToLibraryCallPattern<hivm::LoadOp>,
               CopyOpToLibraryCallPattern<hivm::StoreOp>,
               VectorOpToLibraryCallPattern<hivm::VAddOp>,
               VectorOpToLibraryCallPattern<hivm::VMulOp>,
               VectorOpToLibraryCallPattern<hivm::VSubOp>,
               VectorOpToLibraryCallPattern<hivm::VDivOp>,
               VectorOpToLibraryCallPattern<hivm::VMaxOp>,
               VectorOpToLibraryCallPattern<hivm::VMinOp>,
               VectorOpToLibraryCallPattern<hivm::VOrOp>,
               VectorOpToLibraryCallPattern<hivm::VAndOp>,
               VectorOpToLibraryCallPattern<hivm::VXorOp>,
               VectorOpToLibraryCallPattern<hivm::VExpOp>,
               VectorOpToLibraryCallPattern<hivm::VAbsOp>,
               VectorOpToLibraryCallPattern<hivm::VLnOp>,
               VectorOpToLibraryCallPattern<hivm::VReluOp>,
               VectorOpToLibraryCallPattern<hivm::VRsqrtOp>,
               VectorOpToLibraryCallPattern<hivm::VSqrtOp>,
               VectorOpToLibraryCallPattern<hivm::VRecOp>,
               VectorOpToLibraryCallPattern<hivm::VNotOp>,
               VectorOpToLibraryCallPattern<hivm::VCmpOp>,
               VectorOpToLibraryCallPattern<hivm::VSelOp>,
               VectorOpToLibraryCallPattern<hivm::VShLOp>,
               VectorOpToLibraryCallPattern<hivm::VShROp>,
               VectorOpToLibraryCallPattern<hivm::VDeinterleaveOp>,
               VectorOpToLibraryCallPattern<hivm::VMulextendedOp>,
               VectorOpToLibraryCallPattern<hivm::VPowOp>,
               VGatherOpToLibraryCallPattern,
               VArangeOpToLibraryCallPattern,
               VCastOpToLibraryCallPattern,
               ReduceOpToLibraryCallPattern,
               CumOpWithTempToLibraryCallPattern<hivm::VCumsumOp>,
               CumOpWithTempToLibraryCallPattern<hivm::VCummaxOp>,
               CumOpWithTempToLibraryCallPattern<hivm::VCumminOp>,
               CumOpWithTempToLibraryCallPattern<hivm::VCumprodOp>,
               TransposeOpToLibraryCallPattern,
               DebugOpToLibraryCallPattern,
               VInterleaveOpToLibraryCallPattern,
               PlainOpToLibraryCallPattern<hivm::InitDebugOp>,
               PlainOpToLibraryCallPattern<hivm::FinishDebugOp>,
               TcbPoolInitOpToLibraryCallPattern,
               TcbPoolAllocOpToLibraryCallPattern,
               TcbPoolGetOpToLibraryCallPattern,
               TcbPoolReleaseOpToLibraryCallPattern,
               SyncBlockOpToLibraryCallPattern<hivm::SyncBlockLockOp>,
               SyncBlockOpToLibraryCallPattern<hivm::SyncBlockUnlockOp>,
               SyncBlockOpToLibraryCallPattern<hivm::FreeLockVarOp>,
               CreatePBarriersLowering,
               PBarrierOpToLibraryCallPattern<hivm::PBarrierArriveOp>,
               PBarrierOpToLibraryCallPattern<hivm::PBarrierWaitOp>,
               PBarrierOpToLibraryCallPattern<hivm::PBarrierTryWaitOp>,
               SIMTOpToLibraryCallPattern<hivm::EmbeddingGatherOp>,
               SIMTOpToLibraryCallPattern<hivm::IndirectLoadOp>,
               StrideLoadOpToLibraryCallPattern,
               SIMTOpToLibraryCallPattern<hivm::StrideStoreOp>,
               SIMTOpToLibraryCallPattern<hivm::IndirectStoreOp>,
               SIMTOpToLibraryCallPattern<hivm::GatherTOp>,
               SIMTOpToLibraryCallPattern<hivm::IndexPutOp>,
               SIMTOpToLibraryCallPattern<hivm::ScatterTOp>,
               CustomOpToLibraryCallPattern<hivm::CustomOp>,
               CustomOpToLibraryCallPattern<hivm::CustomMacroOp>,
               FlipOpToLibraryCallPattern,
               SortOpToLibraryCallPattern
               >
               (patterns.getContext());
  // clang-format on
  patterns.add<BrcOpToLibraryCallPattern>(patterns.getContext(), isOpsAligned);
}

} // namespace

LogicalResult ConvertHIVMToStandardRegBasePass::runOnOperation(
    ModuleOp module, bool isOpsAligned, bool markLibCallNoInline) {
  hivm::detail::setMarkLibCallNoInline(markLibCallNoInline);
  ConversionTarget target(*module->getContext());
  target.addLegalDialect<func::FuncDialect, memref::MemRefDialect,
                         arith::ArithDialect, scf::SCFDialect,
                         LLVM::LLVMDialect>();
  target.addLegalOp<hivm::PointerCastOp>();
  // Atomic control-register programming is emitted by the fixpipe conversion
  // and lowered later, together with the other hivm.set_ctrl users.
  target.addLegalOp<hivm::SetCtrlOp>();
  // Abstract Intrinsic Ops must be converted.
  // clang-format off
  target.addIllegalOp<hivm::L12L0Op,
                      hivm::L12BTOp,
                      hivm::MmadL0Op,
                      hivm::MmadL1Op,
                      hivm::BatchMmadL1Op,
                      hivm::Conv1DL1Op,
                      hivm::Conv2DL1Op,
                      hivm::ND2NZOp,
                      hivm::NCHW2NC1HWC0Op,
                      hivm::NCHW2C1HWNC0Op,
                      hivm::NZ2NDOp,
                      hivm::FixpipeOp,
                      hivm::MatmulOp,
                      hivm::CopyOp,
                      hivm::CustomOp,
                      hivm::CustomMacroOp,
                      hivm::LoadOp,
                      hivm::StoreOp,
                      hivm::IndirectStoreOp,
                      hivm::VAddOp,
                      hivm::VMulOp,
                      hivm::VSubOp,
                      hivm::VDivOp,
                      hivm::VMaxOp,
                      hivm::VMinOp,
                      hivm::VOrOp,
                      hivm::VAndOp,
                      hivm::VXorOp,
                      hivm::VExpOp,
                      hivm::VAbsOp,
                      hivm::VLnOp,
                      hivm::VReluOp,
                      hivm::VRsqrtOp,
                      hivm::VSqrtOp,
                      hivm::VRecOp,
                      hivm::VNotOp,
                      hivm::VCastOp,
                      hivm::VCmpOp,
                      hivm::VSelOp,
                      hivm::VArangeOp,
                      hivm::VBrcOp,
                      hivm::VReduceOp,
                      hivm::VCumsumOp,
                      hivm::VCumprodOp,
                      hivm::VCummaxOp,
                      hivm::VCumminOp,
                      hivm::VTransposeOp,
                      hivm::VShLOp,
                      hivm::VShROp,
                      hivm::VInterleaveOp,
                      hivm::VDeinterleaveOp,
                      hivm::VFlipOp,
                      hivm::VMulextendedOp,
                      hivm::VPadOp,
                      hivm::VPowOp,
                      hivm::VGatherOp,
                      hivm::VGatherMaskOp,
                      hivm::DebugOp,
                      hivm::TcbPoolInitOp,
                      hivm::TcbPoolAllocOp,
                      hivm::TcbPoolGetOp,
                      hivm::TcbPoolReleaseOp,
                      hivm::SyncBlockLockOp,
                      hivm::SyncBlockUnlockOp,
                      hivm::FreeLockVarOp,
                      hivm::CreatePBarriersOp,
                      hivm::PBarrierArriveOp,
                      hivm::PBarrierWaitOp,
                      hivm::PBarrierTryWaitOp,
                      hivm::VBS32Op,
                      hivm::MergeSortOp,
                      hivm::VSortPairsOp,
                      hivm::VSortOp,
                      hivm::IndirectLoadOp,
                      hivm::StrideLoadOp,
                      hivm::StrideStoreOp,
                      hivm::IndirectStoreOp,
                      hivm::GatherTOp,
                      hivm::EmbeddingGatherOp,
                      hivm::IndexPutOp,
                      hivm::ScatterTOp
                      >();

  // clang-format on

  RewritePatternSet patterns(module->getContext());
  populateHIVMToStandardConversionPatternsRegBase(patterns, isOpsAligned);
  if (hacc::utils::supportsRegBaseVectorLowering(module))
    patterns.add<UBSortOpToLibraryCallPattern<hivm::VBS32Op>,
                 UBSortOpToLibraryCallPattern<hivm::MergeSortOp>,
                 UBSortOpToLibraryCallPattern<hivm::VSortPairsOp>>(
        patterns.getContext());
  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    return failure();
  }
  // Add canonicalization patterns for subviewOp and forOp.
  RewritePatternSet canonicalPatterns(module->getContext());
  memref::SubViewOp::getCanonicalizationPatterns(
      canonicalPatterns, canonicalPatterns.getContext());
  scf::ForOp::getCanonicalizationPatterns(canonicalPatterns,
                                          canonicalPatterns.getContext());
  if (failed(applyPatternsGreedily(module, std::move(canonicalPatterns)))) {
    return failure();
  }

  // mark DebugOp's global strings as AIC_OR_AIV
  // this cannot be done after LLVM::createGlobalString because that function
  // doesn't return the LLVM::GlobalOp itself (getDefiningOp() doesn't refer to
  // that Op either)
  module->walk([](LLVM::GlobalOp globalOp) {
    if (globalOp.getSymName().starts_with("_debug_prefix_")) {
      globalOp->setAttr(
          mlir::hivm::TFuncCoreTypeAttr::name,
          hivm::TFuncCoreTypeAttr::get(globalOp->getContext(),
                                       hivm::TFuncCoreType::AIC_OR_AIV));
    }
    return WalkResult::advance();
  });
  return success();
}
