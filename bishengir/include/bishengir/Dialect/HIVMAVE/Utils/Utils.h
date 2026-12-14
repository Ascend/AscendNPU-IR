//===- Utils.h - Utilities to support the AVE dialect ------------*- C++-*-===//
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

#ifndef MLIR_DIALECT_AVE_UTILS_UTILS_H
#define MLIR_DIALECT_AVE_UTILS_UTILS_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace hivmave {

Value castToDstVectorType(Value src, VectorType dstTy, OpBuilder &b);

/// Get the indices that the given load/store operation is operating on.
ValueRange getIndices(mlir::Operation *op);

/// Compute the linearized memref offset from a set of indices and strides.
/// The result type must be either index or an integer type.
Value computeLinearMemRefOffset(OpBuilder &builder, Location loc, Value memref,
                                ValueRange indices, Type resultType);

/// Check whether the memref with indices meets the default hardware alignment.
bool isLoadStoreIndexAligned(Value memrefVal,
                             mlir::Operation::operand_range indices);

/// Check whether the memref with indices meets the specified alignment.
bool isLoadStoreIndexAligned(Value memrefVal,
                             mlir::Operation::operand_range indices,
                             uint32_t requiredAlignBytes);

/// Get lowest element number from PGE pattern.
uint32_t getNumfromPgePattern(VFPgeOp pge);

/// Get PGE/PSET pattern.
FailureOr<PgePatternAttr> getPgePatternAttr(PatternRewriter &rewriter,
                                            int64_t trueShape,
                                            int64_t resultShape);

/// Get store element count or size from mask
Value getElemSizeByStoreMask(Value mask, Type dElemType, Location loc,
                             PatternRewriter &rewriter, bool getCnt = false);

/// Create mask using PGE
Value createMaskByPGE(VectorType vecTy, PatternRewriter &rewriter, Location loc,
                      bool allTrue = true);

/// Find the reuseable mask for the masked op.
Value findReuseableMask(Operation *maskedOp, PatternRewriter &rewriter);

/// Find the reuseable mask for the masked op, if find failed, create one
/// PGE op as mask.
Value findReuseableMaskOrCreateOne(Operation *maskedOp, VectorType vecTy,
                                   PatternRewriter &rewriter);

/// Rewrite loop iter_arg to drop unit dims or to fixed hardware types
template <bool DropUnitDimOnly>
struct ForOpLegalization : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rewriter) const override;
  virtual ~ForOpLegalization() = default;
};

/// Safely extracts a constant integer value from a Value.
/// Supports arith.constant, llvm.constant, casts, and function arguments
/// attributes.
std::optional<int64_t> getConstantIntValue(Value val);

/// Tags constant arguments on callee FuncOps for inter-procedural analysis.
void tagConstantArguments(ModuleOp module);

/// Create broadcast op
Operation *getBroadcastOp(Value scalar, VectorType tileType,
                          PatternRewriter &rewriter, const Location &loc);

/// Hardware has no s322s8 / s162s8. Direct s322u8 / s162u8 (and their
/// u32/u16 counterparts) saturate outside the destination range even with
/// the sat flag cleared. For a wrapping narrow, keep the low 8 bits first
/// so the narrow is exact for signed and unsigned destinations alike; the
/// stored i8 bit pattern matches two's-complement wrap.
///
/// `lowByteSplat` and `andMask` are created when not supplied. Pass them to
/// share one splat and one predicate across several narrowing sequences: the
/// intrinsics these lower to are not common-subexpression eliminated.
Operation *createSignedWrapTruncToI8(PatternRewriter &rewriter, Location loc,
                                     Value src, Value mask,
                                     VectorType outVecType, BoolAttr sat,
                                     VCVT_PartTypeAttr part, VCVT_PPTypeAttr pp,
                                     hivm::UnsignedModeAttr s2uAttr,
                                     Value lowByteSplat = {},
                                     Value andMask = {});

/// Sparse vector by interleave
Value sparseByIntlv(Value src, RewriterBase &rewriter, const Location &loc);

/// Dense vector by deinterleave
Value denseByDIntlv(Value src, RewriterBase &rewriter, const Location &loc);

/// Get preg bit width from FunctionDistTypeAttr
int getBitWidthFromAttr(Operation *Op);

/// Force the VectorLayout solver to converge by constraining a None-layout
/// vector value to a specific target layout, then stripping it back to None.
///
/// Inserts a pair of VectorLayoutCastOp:
///   None -> targetLayout -> None
///
/// The input Value must be of VectorType with no layout attribute.
/// Returns the new Value after both casts (VectorType, no layout).
Value constrainVectorLayout(Value src, VecMemType targetLayout,
                            OpBuilder &builder);

/// Checks if a Vector Store/Write operation accesses memory continuously.
/// Logic: LoopStep * MemRefStride == VectorLength
template <typename SourceOp> bool checkVectorStoreContinuity(SourceOp op) {
  // 1. Locate the outer loop (scf::ForOp)
  auto forOp = op->template getParentOfType<scf::ForOp>();
  if (!forOp) {
    return false;
  }

  // 2. Resolve Loop Step
  auto stepValOpt = getConstantIntValue(forOp.getStep());
  if (!stepValOpt) {
    return false;
  }
  int64_t step = *stepValOpt;

  // 3. Identify Base MemRef
  Value currentMemRef;
  if constexpr (std::is_same_v<SourceOp, vector::TransferWriteOp>) {
    currentMemRef = op.getSource();
  } else {
    currentMemRef = op.getBase(); // Assumes op has getBase()
  }

  Value iv = forOp.getInductionVar();
  int64_t targetStride = -1;
  bool foundIV = false;

  // --- Trace Back Logic ---
  while (auto subview = currentMemRef.getDefiningOp<memref::SubViewOp>()) {
    auto offsets = subview.getMixedOffsets();
    int64_t ivDimIdx = -1;

    for (size_t i = 0; i < offsets.size(); ++i) {
      if (auto val = mlir::dyn_cast<Value>(offsets[i])) {
        // Direct IV usage
        if (val == iv) {
          ivDimIdx = static_cast<int64_t>(i);
          break;
        }
        // Usage via IndexCast
        if (auto cast = val.getDefiningOp<arith::IndexCastOp>()) {
          if (cast.getIn() == iv) {
            ivDimIdx = static_cast<int64_t>(i);
            break;
          }
        }
      }
    }

    if (ivDimIdx != -1) {
      auto srcType = mlir::cast<MemRefType>(subview.getSource().getType());
      SmallVector<int64_t> strides;
      int64_t offset;

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      if (failed(getStridesAndOffset(srcType, strides, offset))) {
#else
      if (failed(srcType.getStridesAndOffset(strides, offset))) {
#endif
        return false;
      }

      if (ivDimIdx >= static_cast<int64_t>(strides.size())) {
        return false;
      }

      if (ShapedType::isDynamic(strides[ivDimIdx])) {
        return false;
      }

      targetStride = strides[ivDimIdx];
      foundIV = true;
      break;
    }

    currentMemRef = subview.getSource();
  }

  if (!foundIV) {
    return false;
  }

  // 4. Determine Vector Length
  int64_t vecLen = 1;
  if constexpr (std::is_same_v<SourceOp, vector::TransferWriteOp>) {
    vecLen = op.getVectorType().getNumElements();
  } else {
    Type valType = op.getValueToStore().getType();
    if (auto vecType = mlir::dyn_cast<VectorType>(valType))
      vecLen = vecType.getNumElements();
  }

  // 5. Check Continuity
  bool isContinuous = (step * targetStride) == vecLen;
  return isContinuous;
}

/// Return true when `mask` is provably all-true: a `pge <ALL>`, a `VL<n>`
/// pattern covering the whole mask vector, or a splat true constant.
bool isAllTrueMask(Value mask);

} // namespace hivmave
} // namespace mlir

#endif // MLIR_DIALECT_AVE_UTILS_UTILS_H
