//===- SIMTFastDiv.cpp - SIMT Fast Division Optimization ------------------===//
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
//
// For each 32-bit integer division whose divisor is a function argument or an
// arith.constant (or a tt.splat of either), this pass replaces the division
// with the following sequence, except for explicitly negated signed dividends
// with constant divisors:
//
//   shift = _mlir_ciface_simt_div_magic_shift_uint32_t(divisor)
//   magic = _mlir_ciface_simt_div_magic_mul_uint32_t(divisor, shift)
//   hi    = upper_32_bits( zero_extend(dividend) * zero_extend(magic) )
//   result= (dividend + hi) >> shift
//
// Nonzero, non-power-of-two unsigned literals instead use compile-time
// descriptors and an exact i32 evaluator. Other selected uses keep the legacy
// path above. Its two scalar computations are hoisted to the function entry
// block via ascend_dpx.call_scalar ops, each backed by a
// ttg.local_alloc shared-memory buffer sized for one i32 (= return type size).
//
// The shared-memory results are pulled back via ttg.local_load ops placed
// immediately before each use site:
//   - For scalar i32 divisions the load result type is tensor<1xi32> (the
//     minimum valid ranked tensor type); the captured scalar SSA values from
//     call_scalar are used for the arithmetic replacement because local_load
//     cannot return a bare scalar.
//   - For tensor<Nxi32> divisions the load result type is tensor<1xi32> using
//     the dividend's own encoding.  BroadcastOp (which requires matching
//     encodings on source and result) then broadcasts tensor<1xi32,#enc> to
//     tensor<Nxi32,#enc>, giving element-wise magic multiply and shift.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "bishengir/Dialect/Triton/IR/TritonExtension.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"

namespace bishengir {
namespace triton {

#define GEN_PASS_DEF_SIMTFASTDIV
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

static constexpr char kMagicShiftFn[] =
    "_mlir_ciface_simt_div_magic_shift_uint32_t";
static constexpr char kMagicMulFn[] =
    "_mlir_ciface_simt_div_magic_mul_uint32_t";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Return the i32 BlockArgument that ultimately drives \p divisor, or nullptr.
/// Return true if \p ba is an argument of the entry block of its parent
/// tt.func (i.e. a genuine function argument, not a loop-carried value).
static bool isFuncArg(BlockArgument ba) {
  Block *blk = ba.getOwner();
  if (!blk)
    return false;
  auto *parentOp = blk->getParentOp();
  auto funcOp = dyn_cast_or_null<mlir::triton::FuncOp>(parentOp);
  return funcOp && &funcOp.getBody().front() == blk;
}

/// Returns the i32 BlockArgument driving \p divisor (direct or via tt.splat),
/// only if it is a genuine entry-block function argument. Returns {} otherwise.
static BlockArgument getI32FuncArgDivisor(Value divisor) {
  Value scalar = divisor;
  if (auto splat = divisor.getDefiningOp<SplatOp>())
    scalar = splat.getSrc();
  if (auto ba = dyn_cast<BlockArgument>(scalar))
    if (ba.getType().isInteger(32) && isFuncArg(ba))
      return ba;
  return {};
}

/// Returns the compile-time i32 value if \p divisor is an arith.constant
/// (direct or via tt.splat). Returns std::nullopt otherwise.
static std::optional<int32_t> getI32ConstDivisor(Value divisor) {
  Value scalar = divisor;
  if (auto splat = divisor.getDefiningOp<SplatOp>())
    scalar = splat.getSrc();
  if (!scalar.getType().isInteger(32))
    return std::nullopt;
  if (auto constOp = scalar.getDefiningOp<arith::ConstantOp>())
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
      return static_cast<int32_t>(intAttr.getInt());
  return std::nullopt;
}

struct LiteralUnsignedInfo {
  uint32_t magic;
  unsigned shift;
};

/// Match only nonzero, non-power-of-two literals already accepted by the pass.
/// Compute the unchanged helper descriptor in APInt, not signed host
/// arithmetic.
static std::optional<LiteralUnsignedInfo>
getLiteralUnsignedInfo(int32_t constant) {
  llvm::APInt divisor(32, static_cast<uint32_t>(constant));
  if (divisor.isZero() || divisor.isPowerOf2())
    return std::nullopt;
  unsigned shift = divisor.ceilLogBase2();
  llvm::APInt base = llvm::APInt(64, 1).shl(32);
  llvm::APInt scale = llvm::APInt(64, 1).shl(shift);
  llvm::APInt wideDivisor = divisor.zext(64);
  llvm::APInt magic = (base * (scale - wideDivisor)).udiv(wideDivisor) + 1;
  return LiteralUnsignedInfo{static_cast<uint32_t>(magic.getZExtValue()),
                             shift};
}

static Value createI32LikeConstant(OpBuilder &builder, Location loc, Type type,
                                   uint32_t bits) {
  Value scalar = builder.create<arith::ConstantOp>(
      loc, IntegerAttr::get(builder.getI32Type(), llvm::APInt(32, bits)));
  if (auto tensorType = dyn_cast<RankedTensorType>(type))
    return builder.create<SplatOp>(loc, tensorType, scalar);
  return scalar;
}

/// For even magic, B + magic = 2 * (B/2 + magic/2), where B = 2^32.
/// Otherwise h <= n makes h + ((n - h) >> 1) = floor((n + h)/2) fit i32.
/// Non-power-of-two u32 divisors have 1 <= shift <= 32, so shift - 1 is safe.
static Value createLiteralUnsignedQuotient(OpBuilder &builder, Location loc,
                                           Value dividend,
                                           LiteralUnsignedInfo info,
                                           bool isTensor) {
  bool evenMagic = (info.magic & 1) == 0;
  uint32_t multiplier =
      evenMagic ? (uint32_t{1} << 31) + (info.magic >> 1) : info.magic;
  Value magic =
      createI32LikeConstant(builder, loc, dividend.getType(), multiplier);
  Value hi =
      isTensor
          ? builder.create<triton::MulhiUIOp>(loc, dividend, magic).getResult()
          : builder
                .create<ascend_dpx::UmulhiOp>(loc, dividend.getType(), dividend,
                                              magic)
                .getResult();
  Value average = hi;
  if (!evenMagic) {
    Value one = createI32LikeConstant(builder, loc, dividend.getType(), 1);
    Value delta = builder.create<arith::SubIOp>(loc, dividend, hi);
    Value halfDelta = builder.create<arith::ShRUIOp>(loc, delta, one);
    average = builder.create<arith::AddIOp>(loc, hi, halfDelta);
  }
  Value shift =
      createI32LikeConstant(builder, loc, dividend.getType(), info.shift - 1);
  return builder.create<arith::ShRUIOp>(loc, average, shift);
}

/// Recognize explicit negation without inferring a sign or tracing arbitrary
/// arithmetic. Keep both spellings because canonicalization may use 0 - x.
static bool isExplicitlyNegated(Value value) {
  if (auto splat = value.getDefiningOp<SplatOp>())
    value = splat.getSrc();
  auto isMinusOne = [](Value operand) {
    if (auto splat = operand.getDefiningOp<SplatOp>())
      operand = splat.getSrc();
    llvm::APInt constant;
    return matchPattern(operand, m_ConstantInt(&constant)) &&
           constant.isAllOnes();
  };
  if (auto mul = value.getDefiningOp<arith::MulIOp>())
    return isMinusOne(mul.getLhs()) || isMinusOne(mul.getRhs());
  if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    Value lhs = sub.getLhs();
    if (auto splat = lhs.getDefiningOp<SplatOp>())
      lhs = splat.getSrc();
    return matchPattern(lhs, m_Zero());
  }
  return false;
}

/// Insert a private llvm.func declaration in the module if it does not exist.
static LLVM::LLVMFuncOp ensureDecl(OpBuilder &b, ModuleOp mod, Location loc,
                                   StringRef name, FunctionType fnTy) {
  if (auto fn = mod.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return fn;
  // Convert mlir::FunctionType → LLVM::LLVMFunctionType.
  auto llvmFnTy = LLVM::LLVMFunctionType::get(
      fnTy.getNumResults() > 0 ? fnTy.getResult(0)
                               : LLVM::LLVMVoidType::get(b.getContext()),
      fnTy.getInputs());
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(mod.getBody());
  return util::createLLVMFuncDecl(b, loc, name, llvmFnTy);
}

/// One i32 element in shared memory with \p rank dimensions (shape is all-ones)
/// so that the memdesc rank matches the encoding and is compatible with
/// local_load results carrying multi-dimensional distributed layouts.
static MemDescType buildI32MemDescType(MLIRContext *ctx, unsigned rank) {
  auto smem = SharedMemorySpaceAttr::get(ctx);
  SmallVector<unsigned> ones(rank, 1);
  SmallVector<unsigned> order(rank);
  for (unsigned i = 0; i < rank; ++i)
    order[i] = rank - 1 - i;
  auto ctaLayout =
      CTALayoutAttr::get(ctx, /*ctasPerCGA=*/ones, /*ctasSplitNum=*/ones,
                         /*ctasOrder=*/order);
  auto sharedEnc = SwizzledSharedEncodingAttr::get(
      ctx, /*vec=*/1, /*perPhase=*/1, /*maxPhase=*/1, /*order=*/order,
      ctaLayout);
  SmallVector<int64_t> shape(rank, 1);
  return MemDescType::get(shape, IntegerType::get(ctx, 32), sharedEnc, smem,
                          /*mutableMemory=*/true);
}

/// All-ones tensor<1x…x1xi32> result type for local_load, carrying the
/// provided encoding attribute.  \p rank sets the number of dimensions.
/// Passing \p enc=nullptr uses a fallback blocked encoding whose
/// threadsPerWarp and warpsPerCTA are taken from the module attributes so
/// the layout passes Triton's verifier.
static RankedTensorType buildLoadType(MLIRContext *ctx, Attribute enc,
                                      unsigned rank,
                                      unsigned threadsPerWarp = 32,
                                      unsigned numWarps = 1) {
  auto i32Ty = IntegerType::get(ctx, 32);
  SmallVector<int64_t> shape(rank, 1);
  if (enc)
    return RankedTensorType::get(shape, i32Ty, enc);
  SmallVector<unsigned> ones(rank, 1);
  SmallVector<unsigned> order(rank);
  for (unsigned i = 0; i < rank; ++i)
    order[i] = rank - 1 - i;
  auto ctaLayout = CTALayoutAttr::get(ctx, ones, ones, order);
  SmallVector<unsigned> tpw(rank, 1);
  tpw[rank - 1] = threadsPerWarp;
  SmallVector<unsigned> wpc(rank, 1);
  wpc[0] = numWarps;
  auto blk = BlockedEncodingAttr::get(ctx, ones, tpw, wpc, order, ctaLayout);
  return RankedTensorType::get(shape, i32Ty, blk);
}

// ---------------------------------------------------------------------------
// Per-divisor info built at function entry
// ---------------------------------------------------------------------------

struct MagicInfo {
  Value shmShift;    ///< memdesc<1xi32> buffer for the shift result
  Value shmMul;      ///< memdesc<1xi32> buffer for the magic multiplier result
  Value shiftScalar; ///< i32 SSA value from the shift call_scalar
  Value magicScalar; ///< i32 SSA value from the magic call_scalar
};

// ---------------------------------------------------------------------------
// The pass
// ---------------------------------------------------------------------------

class SIMTFastDivPass : public impl::SIMTFastDivBase<SIMTFastDivPass> {
public:
  void runOnOperation() override {
    mlir::triton::FuncOp func = getOperation();
    if (func.getBody().empty())
      return;

    MLIRContext *ctx = &getContext();
    Location loc = func.getLoc();
    OpBuilder builder(ctx);

    // ------------------------------------------------------------------
    // 1. Walk the function and gather every 32-bit integer division or
    //    remainder whose divisor traces back to a function argument or
    //    an arith.constant.
    // ------------------------------------------------------------------
    struct DivRemWork {
      Operation *op;
      bool isTensor;
      bool isConst;
      bool isRem;               ///< true for remainder, false for division
      BlockArgument divisorArg; ///< valid when !isConst
      int32_t constVal;         ///< valid when isConst
      std::optional<LiteralUnsignedInfo> literalUnsigned;
    };
    SmallVector<DivRemWork> work;

    func.walk([&](Operation *op) {
      Value divisor;
      bool isRem = false;
      if (auto d = dyn_cast<arith::DivSIOp>(op))
        divisor = d.getRhs();
      else if (auto d = dyn_cast<arith::DivUIOp>(op))
        divisor = d.getRhs();
      else if (auto r = dyn_cast<arith::RemSIOp>(op)) {
        divisor = r.getRhs();
        isRem = true;
      } else if (auto r = dyn_cast<arith::RemUIOp>(op)) {
        divisor = r.getRhs();
        isRem = true;
      } else
        return;

      // Temporary containment: the unsigned magic sequence is not valid for
      // arbitrary signed dividends. Leave explicitly negated constant-divisor
      // cases to the backend, without changing the other legacy fast paths.
      if (isa<arith::DivSIOp, arith::RemSIOp>(op) &&
          getI32ConstDivisor(divisor) && isExplicitlyNegated(op->getOperand(0)))
        return;

      bool isTensor = false;
      if (auto tt = dyn_cast<RankedTensorType>(divisor.getType())) {
        if (!tt.getElementType().isInteger(32))
          return;
        isTensor = true;
      } else if (!divisor.getType().isInteger(32)) {
        return;
      }

      if (auto arg = getI32FuncArgDivisor(divisor))
        work.push_back({op, isTensor, /*isConst=*/false, isRem, arg, 0, {}});
      else if (auto cv = getI32ConstDivisor(divisor)) {
        auto literalUnsigned = isa<arith::DivUIOp, arith::RemUIOp>(op)
                                   ? getLiteralUnsignedInfo(*cv)
                                   : std::nullopt;
        work.push_back(
            {op, isTensor, /*isConst=*/true, isRem, {}, *cv, literalUnsigned});
      }
    });

    if (work.empty())
      return;

    // ------------------------------------------------------------------
    // 2. Declare the helper functions in the parent module.
    // ------------------------------------------------------------------
    auto mod = func->getParentOfType<ModuleOp>();
    auto i32Ty = IntegerType::get(ctx, 32);
    auto threadsPerWarp =
        mod->getAttrOfType<IntegerAttr>(AttrNumThreadsPerWarp)
            ? (unsigned)mod->getAttrOfType<IntegerAttr>(AttrNumThreadsPerWarp)
                  .getInt()
            : 32u;
    auto numWarps =
        mod->getAttrOfType<IntegerAttr>(AttrNumWarpsName)
            ? (unsigned)mod->getAttrOfType<IntegerAttr>(AttrNumWarpsName)
                  .getInt()
            : 1u;
    if (llvm::any_of(work,
                     [](const DivRemWork &d) { return !d.literalUnsigned; })) {
      ensureDecl(builder, mod, loc, kMagicShiftFn,
                 FunctionType::get(ctx, {i32Ty}, {i32Ty}));
      ensureDecl(builder, mod, loc, kMagicMulFn,
                 FunctionType::get(ctx, {i32Ty, i32Ty}, {i32Ty}));
    }

    // ------------------------------------------------------------------
    // 3. For each unique (divisor, rank) pair, emit local_alloc +
    //    call_scalar at the very start of the function entry block.
    //    Deduplication is keyed by (argument number, tensor rank) for
    //    func args, or (constant value, tensor rank) for constants.
    //    Different ranks need separate memdesc types so that the
    //    local_load result shape matches.
    // ------------------------------------------------------------------
    builder.setInsertionPointToStart(&func.getBody().front());

    using ArgKey = std::pair<unsigned, unsigned>;
    using ConstKey = std::pair<int32_t, unsigned>;
    llvm::SmallDenseMap<ArgKey, MagicInfo> argToMagic;
    llvm::SmallDenseMap<ConstKey, MagicInfo> constToMagic;

    // Emit the local_alloc + call_scalar pair for a given scalar i32 value.
    auto emitMagic = [&](Value scalarDivisor, unsigned rank) -> MagicInfo {
      auto memDescTy = buildI32MemDescType(ctx, rank);
      Value shmShift = builder.create<LocalAllocOp>(loc, memDescTy);
      Value shiftScalar =
          builder
              .create<mlir::triton::CallScalarOp>(
                  loc, TypeRange{i32Ty}, shmShift,
                  FlatSymbolRefAttr::get(ctx, kMagicShiftFn),
                  ValueRange{scalarDivisor},
                  /*arg_attrs=*/ArrayAttr{}, /*res_attrs=*/ArrayAttr{})
              .getResult(0);
      Value shmMul = builder.create<LocalAllocOp>(loc, memDescTy);
      Value magicScalar =
          builder
              .create<mlir::triton::CallScalarOp>(
                  loc, TypeRange{i32Ty}, shmMul,
                  FlatSymbolRefAttr::get(ctx, kMagicMulFn),
                  ValueRange{scalarDivisor, shiftScalar},
                  /*arg_attrs=*/ArrayAttr{}, /*res_attrs=*/ArrayAttr{})
              .getResult(0);
      return {shmShift, shmMul, shiftScalar, magicScalar};
    };

    for (auto &d : work) {
      if (d.literalUnsigned)
        continue;
      unsigned rank = 1;
      if (d.isTensor)
        rank = cast<RankedTensorType>(d.op->getResultTypes()[0]).getRank();
      if (!d.isConst) {
        ArgKey key{d.divisorArg.getArgNumber(), rank};
        if (!argToMagic.count(key))
          argToMagic[key] = emitMagic(d.divisorArg, rank);
      } else {
        ConstKey key{d.constVal, rank};
        if (!constToMagic.count(key)) {
          Value constV = builder.create<arith::ConstantOp>(
              loc, builder.getIntegerAttr(i32Ty, d.constVal));
          constToMagic[key] = emitMagic(constV, rank);
        }
      }
    }

    // ------------------------------------------------------------------
    // 4. Replace each division / remainder.  local_load ops are emitted
    //    immediately before each use site to make the shm reads explicit.
    //    Both div and rem share the same magic info (call_scalar ops are
    //    deduplicated per divisor in step 3).
    //
    //    div:  quotient = umulhi(dividend, magic) >> shift
    //    rem:  quotient = umulhi(dividend, magic) >> shift
    //          result   = dividend - quotient * divisor
    // ------------------------------------------------------------------
    for (auto &d : work) {
      unsigned rank = 1;
      if (d.isTensor)
        rank = cast<RankedTensorType>(d.op->getResultTypes()[0]).getRank();
      // Corrected literals have no descriptor entry, even when a legacy signed
      // use shares their constant/rank. Only legacy users consult these maps.
      MagicInfo *mi = nullptr;
      if (!d.literalUnsigned)
        mi = d.isConst ? &constToMagic[{d.constVal, rank}]
                       : &argToMagic[{d.divisorArg.getArgNumber(), rank}];
      builder.setInsertionPoint(d.op);
      // Keep the source location of the original division so the expanded
      // magic-multiply sequence is attributed to the original line instead
      // of the function definition line.
      Location opLoc = d.op->getLoc();
      // Intermediate instructions only keep the source line, not the variable
      // name of the original op. Otherwise an intermediate pointer value (the
      // magic/shift load) would be recorded as the type of the variable that
      // the expanded computation defines.
      Location innerLoc = opLoc;
      if (auto nameLoc = dyn_cast<NameLoc>(opLoc))
        innerLoc = nameLoc.getChildLoc();
      bool isSigned = isa<arith::DivSIOp>(d.op) || isa<arith::RemSIOp>(d.op);

      // Extract dividend and divisor uniformly for div and rem ops.
      Value dividend, origDivisor;
      if (d.isRem) {
        dividend = isSigned ? cast<arith::RemSIOp>(d.op).getLhs()
                            : cast<arith::RemUIOp>(d.op).getLhs();
        origDivisor = isSigned ? cast<arith::RemSIOp>(d.op).getRhs()
                               : cast<arith::RemUIOp>(d.op).getRhs();
      } else {
        dividend = isSigned ? cast<arith::DivSIOp>(d.op).getLhs()
                            : cast<arith::DivUIOp>(d.op).getLhs();
        origDivisor = isSigned ? cast<arith::DivSIOp>(d.op).getRhs()
                               : cast<arith::DivUIOp>(d.op).getRhs();
      }

      // Compute the quotient using magic multiply + shift. The quotient is the
      // final value only for a plain division; for a remainder it feeds the
      // subtraction, so only the latter keeps the original op's location.
      Location quotientLoc = d.isRem ? innerLoc : opLoc;
      Value quotient;
      if (d.literalUnsigned) {
        quotient = createLiteralUnsignedQuotient(
            builder, innerLoc, dividend, *d.literalUnsigned, d.isTensor);
        if (!d.isRem)
          quotient.getDefiningOp()->setLoc(opLoc);
      } else if (!d.isTensor) {
        // ---- Scalar i32 ------------------------------------------------
        auto loadTy =
            buildLoadType(ctx, /*enc=*/nullptr, rank, threadsPerWarp, numWarps);
        builder.create<LocalLoadOp>(innerLoc, loadTy, mi->shmShift);
        builder.create<LocalLoadOp>(innerLoc, loadTy, mi->shmMul);

        Value hi32 = builder.create<mlir::ascend_dpx::UmulhiOp>(
            innerLoc, i32Ty, dividend, mi->magicScalar);
        Value sum = builder.create<arith::AddIOp>(innerLoc, hi32, dividend);
        quotient =
            builder.create<arith::ShRUIOp>(quotientLoc, sum, mi->shiftScalar)
                .getResult();

      } else {
        // ---- Tensor<Nxi32> ---------------------------------------------
        auto resTy = cast<RankedTensorType>(d.op->getResultTypes()[0]);
        Attribute enc = resTy.getEncoding();

        auto loadTy = buildLoadType(ctx, enc, resTy.getRank());
        Value magicLoad =
            builder.create<LocalLoadOp>(innerLoc, loadTy, mi->shmMul);
        Value shiftLoad =
            builder.create<LocalLoadOp>(innerLoc, loadTy, mi->shmShift);

        Value magicTensor =
            builder.create<BroadcastOp>(innerLoc, resTy, magicLoad);
        Value shiftTensor =
            builder.create<BroadcastOp>(innerLoc, resTy, shiftLoad);

        Value hi32 =
            builder.create<triton::MulhiUIOp>(innerLoc, dividend, magicTensor);
        Value sum = builder.create<arith::AddIOp>(innerLoc, hi32, dividend);
        quotient = builder.create<arith::ShRUIOp>(quotientLoc, sum, shiftTensor)
                       .getResult();
      }

      // For division the result is the quotient directly.
      // For remainder: result = dividend - quotient * divisor.
      Value result = quotient;
      if (d.isRem) {
        Value mul =
            builder.create<arith::MulIOp>(innerLoc, quotient, origDivisor);
        result = builder.create<arith::SubIOp>(opLoc, dividend, mul);
      }

      d.op->getResult(0).replaceAllUsesWith(result);
      d.op->erase();
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createSIMTFastDivPass() {
  return std::make_unique<SIMTFastDivPass>();
}

} // namespace triton
} // namespace bishengir
