//===----------------------- NormalizeArith.cpp ---------------------------===//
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

#include "bishengir/Dialect/Arith/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <optional>
#include <utility>

namespace mlir {
#define GEN_PASS_DEF_NORMALIZEARITH
#include "bishengir/Dialect/Arith/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
namespace {

struct NormalizeArithPass
    : public impl::NormalizeArithBase<NormalizeArithPass> {
  using NormalizeArithBase<NormalizeArithPass>::NormalizeArithBase;

public:
  void runOnOperation() override;
};

// arith.uitofp : vector<1x1x128xi1> to vector<1x1x128xf16>

FloatAttr createF16AttrWithBF16ValueBits(MLIRContext *ctx) {
  // BF16 encoding of 1.0 is 0x3F80
  uint16_t bf16Bits = 0x3F80;
  // Construct a 16-bit APInt from the BF16 bits
  llvm::APInt bitPattern(16, bf16Bits);
  // Use f16 semantics to interpret the BF16 bit pattern
  llvm::APFloat fakeF16Value(llvm::APFloat::IEEEhalf(), bitPattern);

  // Create a FloatAttr with f16 type but BF16 bit pattern
  return FloatAttr::get(FloatType::getF16(ctx), fakeF16Value);
}

static std::optional<DenseElementsAttr>
getDenseAttr(VectorType dstVecTy, double splatValue, PatternRewriter &rewriter,
             bool isBitCastedToBF16 = false) {
  Attribute scalarAttr;
  Type elemType = dstVecTy.getElementType();
  if (elemType.isF16()) {
    if (isBitCastedToBF16)
      scalarAttr = createF16AttrWithBF16ValueBits(rewriter.getContext());
    else
      scalarAttr = rewriter.getF16FloatAttr(splatValue);
  } else if (elemType.isF32()) {
    scalarAttr = rewriter.getF32FloatAttr(splatValue);
  } else if (elemType.isInteger()) {
    int64_t intVal = static_cast<int64_t>(splatValue);
    scalarAttr = rewriter.getIntegerAttr(elemType, intVal);
  } else {
    llvm::errs() << "Unsupported element type for splat constant\n";
    return std::nullopt;
  }
  return DenseElementsAttr::get(dstVecTy, scalarAttr);
}

static Operation *getArithSelectOnZerosAndOnes(Value condition,
                                               VectorType dstVecTy,
                                               Location loc,
                                               PatternRewriter &rewriter,
                                               bool isBitCastedToBF16 = false) {

  auto denseZeros = getDenseAttr(dstVecTy, 0.0, rewriter);
  auto denseOnes = getDenseAttr(dstVecTy, 1.0, rewriter, isBitCastedToBF16);
  if (!denseZeros.has_value() || !denseOnes.has_value())
    return nullptr;
  auto zerosVal =
      rewriter.create<arith::ConstantOp>(loc, dstVecTy, *denseZeros);
  auto onesVal = rewriter.create<arith::ConstantOp>(loc, dstVecTy, *denseOnes);
  auto selectOp = rewriter.create<arith::SelectOp>(loc, dstVecTy, condition,
                                                   onesVal, zerosVal);
  return selectOp;
}



template <typename BinaryOp>
struct NormalizeArithMathScalarBinary : public OpRewritePattern<BinaryOp> {
  using OpRewritePattern<BinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(BinaryOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    if (lhs.getType().isIntOrFloat() && rhs.getType().isIntOrFloat()) {
      Type elementTypeLhs = lhs.getType();
      int64_t vecSizeLhs =
        mlir::utils::getVectorSizeByElementType(elementTypeLhs);
      VectorType brcVecLhsTy = VectorType::get({vecSizeLhs}, lhs.getType());
      Type elementTypeRhs = rhs.getType();
      int64_t vecSizeRhs =
        mlir::utils::getVectorSizeByElementType(elementTypeRhs);
      VectorType brcVecRhsTy = VectorType::get({vecSizeRhs}, rhs.getType());

      Value lhsBrc = rewriter.create<vector::BroadcastOp>(loc, brcVecLhsTy, lhs);
      Value rhsBrc = rewriter.create<vector::BroadcastOp>(loc, brcVecRhsTy, rhs);
      auto brcBinary = rewriter.create<BinaryOp>(loc, lhsBrc, rhsBrc);
      auto extractOp = rewriter.create<vector::ExtractOp>(loc, brcBinary.getResult(), 0);
      rewriter.replaceOp(op, extractOp);
      return success();
    }
    return failure();
  }
};

template <typename UnaryOp>
struct NormalizeArithMathScalarUnary : public OpRewritePattern<UnaryOp> {
  using OpRewritePattern<UnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(UnaryOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto hs = op.getOperand();
    if (hs.getType().isIntOrFloat()) {
      Type elementTypehs = hs.getType();
      int64_t vecSizehs =
        mlir::utils::getVectorSizeByElementType(elementTypehs);
      VectorType brcVecTy = VectorType::get({vecSizehs}, hs.getType());
      Value hsBrc = rewriter.create<vector::BroadcastOp>(loc, brcVecTy, hs);

      auto brcUnary = rewriter.create<UnaryOp>(loc, hsBrc);
      auto extractOp = rewriter.create<vector::ExtractOp>(loc, brcUnary.getResult(), 0);
      rewriter.replaceOp(op, extractOp);
      return success();
    }
    return failure();
  }
};

template <typename CastOp>
struct ConvertCastBoolToOtherTypeBySelect : public OpRewritePattern<CastOp> {
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {

    if (!isa<CastOpInterface>(op.getOperation()))
      return failure();
    auto src = op.getIn();
    VectorType srcVecTy = dyn_cast<VectorType>(src.getType());
    auto dst = op.getOut();
    VectorType dstVecTy = dyn_cast<VectorType>(dst.getType());
    // only normalize when input is a vector of i1
    if (!srcVecTy || !dstVecTy ||
        srcVecTy.getElementType().getIntOrFloatBitWidth() != 1)
      return failure();
    Location loc = op.getLoc();
    // v300 does not support vsel on bf16
    // FIXME: If src is from the result of compare op, v300 does not support
    // vcmp on bf16, the bf16 operands of compare op will be cast to f32 in
    // LegalizeBF16Pass, so after lowering to HIVMIntrinOp, vcmp of f32 will
    // get 64xi1 and cannot be used to instruct the selection of f16 or bf16,
    // so here we select f32 and cast f32 to bf16. But if src is not from the
    // result of compare op, select f32 may cause wrong result.
    if (dstVecTy.getElementType().isBF16()) {
      // using truncf to cast bf16 from f32
      VectorType f32VecTy =
          VectorType::get(dstVecTy.getShape(), rewriter.getF32Type());
      Operation *f32Select =
          getArithSelectOnZerosAndOnes(src, f32VecTy, loc, rewriter, true);
      auto castToBf16Op = rewriter.create<arith::TruncFOp>(
          loc, dstVecTy, cast<arith::SelectOp>(f32Select).getResult());
      rewriter.replaceOp(op, castToBf16Op);
      return success();
    }
    // When condition shape is [1, 64] and dstVecTy dtype is i8,
    // need to transfer select to: select + cast
    auto srcNumel = utils::getStaticTotalSize(srcVecTy.getShape());
    if (srcNumel == 64 && dstVecTy.getElementType().isInteger(8)) {
      VectorType I32VecTy =
          VectorType::get(dstVecTy.getShape(), rewriter.getI32Type());
      Operation *I32Select =
          getArithSelectOnZerosAndOnes(src, I32VecTy, loc, rewriter, true);
      auto castToI8Op = rewriter.create<arith::TruncIOp>(
          loc, dstVecTy, cast<arith::SelectOp>(I32Select).getResult());
      rewriter.replaceOp(op, castToI8Op);
      return success();
    }

    auto selectOp = getArithSelectOnZerosAndOnes(src, dstVecTy, loc, rewriter);
    rewriter.replaceOp(op, selectOp);
    return success();
  }
};

// This pattern is driven by the following test cases:
//
// 1) vector<i32> -> vector<index> index_cast feeding ONLY vector.gather
//    should be eliminated:
//
//    %idx_i = arith.index_cast %idx : vector<64xi32> to vector<64xindex>
//    %v = vector.gather %tbl[%c0] [%idx_i] ...
//
//    After rewrite, vector.gather directly consumes vector<64xi32> indices
//    and the index_cast must disappear.
template <typename CastOp>
struct ElimVectorIndexCastPattern : public OpRewritePattern<CastOp> {
  using OpRewritePattern<CastOp>::OpRewritePattern;

  static bool isVecIntToVecIndex(Type srcTy, Type dstTy) {
    auto srcV = dyn_cast<VectorType>(srcTy);
    auto dstV = dyn_cast<VectorType>(dstTy);
    if (!srcV || !dstV)
      return false;
    if (srcV.getShape() != dstV.getShape())
      return false;
    auto srcElem = dyn_cast<IntegerType>(srcV.getElementType());
    if (!srcElem)
      return false;
    if (!isa<IndexType>(dstV.getElementType()))
      return false;
    return true;
  }

  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getIn();
    Value dst = op.getOut();
    if (!isVecIntToVecIndex(src.getType(), dst.getType()))
      return failure();

    const bool allUsersAreGather =
        llvm::all_of(op->getUsers(), [](const auto &user) {
          return isa<vector::GatherOp>(user);
        });

    if (!allUsersAreGather)
      return failure();

    rewriter.replaceOp(op, src);
    return success();
  }
};

/// Pick the index width an AVE gather for `resultElemTy` accepts.
///
/// The hardware interface is width dependent, not uniformly 32-bit: the CANN
/// clang header (__clang_cce_vector_intrinsics_legacy.h) declares
/// `__VF_VGATHER2(half, f16, u16, f16, v128)`, `... (int8_t, s16, u16, s8,
/// v256)` and `... (float, f32, u32, f32, v64)`, so 8-bit and 16-bit elements
/// take a 16-bit offset while 32-bit elements take a 32-bit one. The
/// `v64i32` index register in the LLVM intrinsic is only the 2048-bit carrier
/// (IntrinsicsHIVM.td), and the upper half of a lane is unused for a u16
/// offset. NormalizeVector already follows the same split when it rebuilds
/// strided reads into gathers.
///
/// Elements wider than 32 bits have no gather intrinsic; keep the 32-bit index
/// so the failure stays at legalization rather than here.
static unsigned getGatherIndexBitWidth(Type resultElemTy) {
  return resultElemTy.getIntOrFloatBitWidth() <= 16 ? 16 : 32;
}

/// Rewrite an index-typed gather index vector into an integer vector of
/// `indexBitWidth` bits.
///
/// ElimVectorIndexCastPattern above needs an arith.index_cast to anchor on and
/// only removes that cast. Linalg's calculateGatherOffset builds the gather
/// index vector with the canonical vector type of `index`, so when the offset
/// folds to a value no cast remains and an index-typed vector survives into
/// ConvertVectorToHIVMAVE. That conversion forwards the index vector into
/// ave.hir.vgather unaudited, ConvertArithToHIVMAVE marks every vector
/// arith.constant illegal, and the constant lowering pattern rejects `index`
/// because it is not a valid HIVM tile element type. The pass then fails with
/// "failed to legalize operation 'arith.constant'" far away from the real
/// cause. The gather index has to become an integer vector before AVE
/// conversion no matter what.
///
/// The three producers linalg can leave behind are handled here: a splat or
/// dense integer constant, vector.step (whose ODS restricts the element type
/// to index, so it is materialized as a constant), and a scalar index
/// broadcast.
static Value materializeGatherIndex(PatternRewriter &rewriter, Location loc,
                                    Value indexVec, unsigned indexBitWidth) {
  auto indexVecTy = dyn_cast<VectorType>(indexVec.getType());
  if (!indexVecTy || indexVecTy.getRank() != 1 ||
      !indexVecTy.getElementType().isIndex())
    return Value();

  // A scalable shape has no fixed lane count, so neither the materialized
  // constant nor an index-width rewrite is meaningful here. The A5 pipeline
  // never produces one; leave it to the verifier instead of inventing a
  // fixed-width vector.
  if (indexVecTy.isScalable())
    return Value();

  // The index vector may be a block argument, an scf.for iter_arg, or the
  // result of an op this helper does not rebuild. All producers below are
  // matched through the null-safe typed accessor.
  Operation *defOp = indexVec.getDefiningOp();
  if (!defOp)
    return Value();

  // Keep the scalable dims consistent with the source even though scalable
  // vectors are rejected above: VectorType::get(shape, type) defaults to all
  // fixed dims, and an arith.constant whose value type keeps a scalable dim
  // but whose result type does not fails verification.
  VectorType intVecTy = VectorType::get(indexVecTy.getShape(),
                                        rewriter.getIntegerType(indexBitWidth),
                                        indexVecTy.getScalableDims());

  // arith.constant dense<..> : vector<Nxindex>. Index elements are stored at
  // IndexType::kInternalStorageBitWidth (64) and mapValues asserts that the
  // callback returns an APInt as wide as the new element type, so the values
  // are truncated, not extended; sextOrTrunc also covers a narrower index
  // storage width. Bail out instead of wrapping a value the index cannot
  // hold: a gather offset addresses at most one tile, so an out-of-range
  // element means the index vector is already wrong, and the later
  // legalization error beats silently gathering from a different address.
  if (auto constOp = dyn_cast<arith::ConstantOp>(defOp)) {
    auto dense = dyn_cast<DenseIntElementsAttr>(constOp.getValue());
    if (!dense)
      return Value();
    if (!llvm::all_of(dense.getValues<APInt>(), [&](const APInt &value) {
          return value.isSignedIntN(indexBitWidth);
        }))
      return Value();
    return rewriter.create<arith::ConstantOp>(
        loc, intVecTy,
        dense.mapValues(rewriter.getIntegerType(indexBitWidth),
                        [&](const APInt &value) {
                          return value.sextOrTrunc(indexBitWidth);
                        }));
  }

  // vector.step : vector<Nxindex> is the linear sequence 0..N-1.
  if (isa<vector::StepOp>(defOp)) {
    SmallVector<APInt> values;
    int64_t numElements = indexVecTy.getNumElements();
    values.reserve(numElements);
    for (int64_t i = 0; i < numElements; ++i)
      values.push_back(APInt(indexBitWidth, i));
    return rewriter.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(intVecTy, values));
  }

  // vector.broadcast %idx : index -> vector<Nxindex>. The scalar must be
  // narrowed with the same rule as the constant branch; an index_cast to the
  // target width is that rule (it wraps, so it is only reached for values the
  // producer already proved in range).
  if (auto broadcastOp = dyn_cast<vector::BroadcastOp>(defOp)) {
    Value src = broadcastOp.getSource();
    if (!src.getType().isIndex())
      return Value();
    return rewriter.create<vector::BroadcastOp>(
        loc, intVecTy,
        rewriter.create<arith::IndexCastOp>(
            loc, rewriter.getIntegerType(indexBitWidth), src));
  }

  return Value();
}

struct NormalizeGatherIndexVectorPattern
    : public OpRewritePattern<vector::GatherOp> {
  using OpRewritePattern<vector::GatherOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::GatherOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getIndexVec().getType().getElementType().isIndex())
      return failure();

    // A vector.mask region may hold at most the masked operation plus its
    // terminator, so the replacement producers have to be materialized
    // outside the innermost mask that encloses the gather. The standard
    // pipeline lowers vector.mask before this pass, but this pass is public
    // and can be run on its own.
    Operation *insertBefore = op;
    while (auto maskOp =
               dyn_cast_or_null<vector::MaskOp>(insertBefore->getParentOp()))
      insertBefore = maskOp;
    rewriter.setInsertionPoint(insertBefore);

    unsigned indexBitWidth =
        getGatherIndexBitWidth(op.getType().getElementType());
    Value newIndexVec = materializeGatherIndex(rewriter, op.getLoc(),
                                               op.getIndexVec(), indexBitWidth);
    if (!newIndexVec)
      return failure();
    rewriter.modifyOpInPlace(
        op, [&] { op.getIndexVecMutable().assign(newIndexVec); });
    return success();
  }
};

} // namespace

void NormalizeArithPass::runOnOperation() {
  auto funcOp = getOperation();
  if (!hivm::isVF(funcOp))
    return;

  RewritePatternSet patterns(&getContext());
  patterns.add<ConvertCastBoolToOtherTypeBySelect<arith::ExtSIOp>,
               ConvertCastBoolToOtherTypeBySelect<arith::ExtUIOp>,
               ConvertCastBoolToOtherTypeBySelect<arith::SIToFPOp>,
               ConvertCastBoolToOtherTypeBySelect<arith::UIToFPOp>,
               ElimVectorIndexCastPattern<arith::IndexCastOp>,
               ElimVectorIndexCastPattern<arith::IndexCastUIOp>,
               NormalizeGatherIndexVectorPattern,
               NormalizeArithMathScalarBinary<arith::AddFOp>,
               NormalizeArithMathScalarBinary<arith::DivFOp>,
               NormalizeArithMathScalarUnary<math::SqrtOp>>(&getContext());
  (void)applyPatternsGreedily(funcOp, std::move(patterns));
}

std::unique_ptr<Pass> arith::createNormalizeArithPass() {
  return std::make_unique<NormalizeArithPass>();
}
