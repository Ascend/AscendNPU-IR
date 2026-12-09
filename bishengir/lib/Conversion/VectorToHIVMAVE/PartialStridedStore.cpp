//===- PartialStridedStore.cpp - Short strided stores ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/VectorToHIVMAVE/PartialStridedStore.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::hivmave;

std::optional<LogicalResult>
mlir::hivmave::vector_lowering::lowerPartialStridedStore(
    vector::TransferWriteOp write, PatternRewriter &rewriter) {
  auto type = write.getVectorType();
  auto lanes = type.getNumElements();
  auto bits = type.getElementTypeBitWidth();
  int64_t capacity = hivm::util::VL_BITS / bits;
  if (type.getRank() != 1 || write.getMask() || lanes <= 1 || lanes >= capacity)
    return std::nullopt;

  auto memref = cast<MemRefType>(write.getSource().getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(utils::getStridesAndOffsetCompat(memref, strides, offset)) ||
      strides.back() <= 1)
    return std::nullopt;
  int64_t stride = strides.back();
  auto pattern = getPgePatternAttr(rewriter, lanes, capacity);
  if (failed(pattern))
    return std::nullopt;
  if (static_cast<uint64_t>(stride) > llvm::maxUIntN(bits) / (lanes - 1))
    return write.emitOpError(
               "strided UB store element offset exceeds the unsigned ")
           << bits << "-bit scatter index";

  // VSCATTER consumes full registers. Limit both the offsets and the stores
  // to the logical lanes, including when the destination has a nonzero base.
  Location loc = write.getLoc();
  auto indexType = VectorType::get({capacity}, rewriter.getIntegerType(bits));
  auto mask = rewriter.create<VFPgeOp>(
      loc, indexType.clone(rewriter.getI1Type()), *pattern);
  auto zero = rewriter.create<arith::ConstantIntOp>(loc, 0, bits);
  auto lane = rewriter.create<VFVCIOp>(loc, indexType, zero, VCIType::INCREASE);
  auto pitch = rewriter.create<arith::ConstantIntOp>(loc, stride, bits);
  auto indices = rewriter.create<VFMulsOp>(loc, indexType, lane, pitch, mask);
  Value data =
      rewriter
          .create<UnrealizedConversionCastOp>(
              loc, indexType.clone(type.getElementType()), write.getVector())
          .getResult(0);
  rewriter.replaceOpWithNewOp<VFScatterOp>(
      write, write.getSource(), write.getIndices(), indices, mask, data);
  return success();
}
