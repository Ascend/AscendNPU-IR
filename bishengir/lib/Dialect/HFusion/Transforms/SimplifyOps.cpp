//===- SimplifyOps.cpp ------- Simplify operations ------------------------===//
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
#include "bishengir/Conversion/TorchToHFusion/Rewrite.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/Utils/FloatZeroFold.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hfusion-simplify-ops"

namespace mlir {
#define GEN_PASS_DEF_SIMPLIFYOPS
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hfusion;

namespace {
struct SimplifyOpsPass : public impl::SimplifyOpsBase<SimplifyOpsPass> {
public:
  void runOnOperation() final;
};

// TODO: Optimize to solve it generally by canonicalize
bool isSafeToSimplifyCast(CastOp castOp) {
  auto inputType = getElementTypeOrSelf(castOp.getInputs().front());
  auto outputType = getElementTypeOrSelf(castOp.getOutputs().front());
  // Blacklist for now:
  // 1. Not allowing cross data type cast simplify
  return !((isa<FloatType>(inputType) && outputType.isInteger()) ||
           (inputType.isInteger() && isa<FloatType>(outputType)));
}

// ---------------------------------------------------------------------------
// Cast chain folding guards
//
// CastOpPattern removes a whole cast chain when the innermost input and the
// outermost result share the same element type, i.e. when the composition
// looks like the identity. That is only true when no step drops information:
//
//   * an integer step drops the high bits when it narrows;
//   * an `int -> float` step drops the low bits when the float mantissa is
//     narrower than the integer;
//   * a `float -> int` step truncates the fraction and clips the exponent
//     range, so it is only exact for integer values that already fit.
//
// For chains whose source type is an integer this can be decided locally: an
// integer type carries its width in bits and a float type carries exactly the
// `getFPMantissaWidth()`-bit integers, so the chain is the identity exactly
// when no intermediate value is narrower than the source type. Such chains are
// semantically meaningful and must be kept: e.g. `remui i8` is widened to i16
// for codegen and can produce 0xFFFF for a zero divisor, which must be
// truncated back to 0xFF before the value is consumed, and an i8 `cdiv`
// narrows through `f16` so that a zero divisor saturates to 127 instead of
// 32767.
//
// A floating point source type admits values with a fraction or an out-of-range
// exponent, so the capacity model does not apply there and a chain crossing the
// integer domain cannot be proven to be the identity; pure floating point
// chains keep the pre-existing precision-rank policy.
// ---------------------------------------------------------------------------

// Number of bits of integer information an element type can carry without
// loss. Floating point types are exact for every `getFPMantissaWidth()`-bit
// integer, and every rounding mode is the identity on such values.
static std::optional<unsigned> getExactIntegerCapacity(Type elemType) {
  if (auto intType = dyn_cast<IntegerType>(elemType))
    return intType.getWidth();
  if (auto floatType = dyn_cast<FloatType>(elemType))
    return floatType.getFPMantissaWidth();
  return std::nullopt;
}

// Element type that survives folding. `castChain` is consumer-to-producer and a
// foldable chain has the same element type at both ends, so this is the input
// of the innermost cast.
static Type getCastChainSourceType(ArrayRef<CastOp> castChain) {
  // CastOp accessors are not const, so copy the op wrapper before reading it.
  CastOp innermost = castChain.back();
  return getElementTypeOrSelf(innermost.getInputs().front().getType());
}

// True when any cast of the chain crosses the integer/floating point boundary.
static bool crossesIntegerDomain(ArrayRef<CastOp> castChain) {
  for (CastOp castOp : castChain) {
    Type inputType = getElementTypeOrSelf(castOp.getInputs().front().getType());
    Type outputType =
        getElementTypeOrSelf(castOp.getOutputs().front().getType());
    if (inputType.isInteger() != outputType.isInteger())
      return true;
  }
  return false;
}

// A chain of casts is value preserving when every intermediate value can still
// hold every value of the source type: no intermediate capacity may drop below
// the source capacity. A step that narrows below it drops bits that a later
// widening step cannot restore. This is a source-width test and not a phase
// test: a chain that narrows and widens again while staying at or above the
// source width (e.g. `i16 -> i64 -> i32 -> i64 -> i16`) is still an identity
// and may be folded.
static bool isValuePreservingCastChain(ArrayRef<CastOp> castChain) {
  std::optional<unsigned> sourceCapacity =
      getExactIntegerCapacity(getCastChainSourceType(castChain));
  if (!sourceCapacity)
    return false;

  // Every intermediate value is the output of one of the casts (the source is
  // the input of the innermost one), so comparing the outputs is sufficient.
  for (CastOp castOp : castChain) {
    std::optional<unsigned> capacity = getExactIntegerCapacity(
        getElementTypeOrSelf(castOp.getOutputs().front().getType()));
    if (!capacity || *capacity < *sourceCapacity)
      return false;
  }
  return true;
}

// True when any cast in the chain asks for saturation.
static bool hasSaturatingCast(ArrayRef<CastOp> castChain) {
  for (CastOp castOp : castChain)
    if (castOp.getEnableSaturate())
      return true;
  return false;
}

// Signedness of the value produced by `castOp`. Integer outputs use the
// explicit unsigned_mode when it is non-default; otherwise the cast kind
// describes the conversion.
static bool isUnsignedOutput(CastOp castOp) {
  Type outputType = getElementTypeOrSelf(castOp.getOutputs().front().getType());
  if (outputType.isInteger()) {
    UnsignedMode mode = castOp.getUnsignedMode();
    if (mode != UnsignedMode::SI2SI)
      return mode == UnsignedMode::UI2UI || mode == UnsignedMode::SI2UI;
  }
  return castOp.getCast() == TypeFn::cast_unsigned;
}

// Signedness of the chain source, read from the innermost cast. A saturating
// innermost cast carries its input signedness in unsigned_mode; otherwise the
// cast kind tells whether the source is sign- or zero-extended.
static bool isUnsignedSource(CastOp castOp) {
  Type inputType = getElementTypeOrSelf(castOp.getInputs().front().getType());
  Type outputType = getElementTypeOrSelf(castOp.getOutputs().front().getType());
  if (inputType.isInteger() && outputType.isInteger()) {
    UnsignedMode mode = castOp.getUnsignedMode();
    if (mode != UnsignedMode::SI2SI)
      return mode == UnsignedMode::UI2SI || mode == UnsignedMode::UI2UI;
  }
  return castOp.getCast() == TypeFn::cast_unsigned;
}

// A signedness reinterpretation changes the numeric value even when the output
// type can hold the original range. Example:
//
//   i8 --si2si--> i16 --ui2fp--> f32 --si2si--> i8
//
// `si2si` writes a signed i16 (-1); `ui2fp` reads the same bits as unsigned
// (65535.0), which is outside i8's range even though every output type's range
// contains i8. Keep the chain when a consumer reads its integer input with a
// different signedness than the producer wrote it, and when a float-to-int
// step changes the sign of the float value. This is a per-hop check; the final
// range check alone cannot see an intermediate reinterpretation.
static bool isSignednessPreservingCastChain(ArrayRef<CastOp> castChain) {
  for (size_t index = 0; index + 1 < castChain.size(); ++index) {
    CastOp consumer = castChain[index];
    CastOp producer = castChain[index + 1];
    Type inputType =
        getElementTypeOrSelf(consumer.getInputs().front().getType());
    if (inputType.isInteger()) {
      if (isUnsignedOutput(producer) != isUnsignedSource(consumer))
        return false;
      continue;
    }

    if (!isa<FloatType>(inputType) ||
        !getElementTypeOrSelf(consumer.getOutputs().front().getType())
             .isInteger())
      continue;

    // float -> int: the float sign is fixed by the producer's integer source.
    if (!getElementTypeOrSelf(producer.getInputs().front().getType())
             .isInteger())
      return false;
    if (isUnsignedSource(producer) != isUnsignedOutput(consumer))
      return false;
  }
  return true;
}

// Does the exact value range of `outputType` contain every value of a
// `sourceWidth`-bit integer with the given signedness?
static bool containsIntegerRange(Type outputType, bool outputUnsigned,
                                 unsigned sourceWidth, bool sourceUnsigned) {
  if (auto intType = dyn_cast<IntegerType>(outputType)) {
    unsigned outputWidth = intType.getWidth();
    if (sourceUnsigned)
      return outputUnsigned ? outputWidth >= sourceWidth
                            : outputWidth > sourceWidth;
    // A signed source has negative values, so an unsigned output can never
    // contain it.
    return outputUnsigned ? false : outputWidth >= sourceWidth;
  }
  if (auto floatType = dyn_cast<FloatType>(outputType)) {
    unsigned mantissa = floatType.getFPMantissaWidth();
    return sourceUnsigned ? sourceWidth <= mantissa
                          : sourceWidth <= mantissa + 1;
  }
  return false;
}

// Value-range check used when the chain contains a saturating cast or a
// floating point hop. Walk every output type: the chain is foldable only when
// each output's exact range contains the whole source range. Comparing widths
// and signedness is enough because integer/float ranges are intervals.
static bool isRangePreservingCastChain(ArrayRef<CastOp> castChain) {
  Type sourceType = getCastChainSourceType(castChain);
  auto sourceInt = dyn_cast<IntegerType>(sourceType);
  if (!sourceInt)
    return false;
  // The output-range check alone misses an intermediate signedness
  // reinterpretation (see the si2si -> ui2fp example above), so check it hop
  // by hop first.
  if (!isSignednessPreservingCastChain(castChain))
    return false;

  bool sourceUnsigned = isUnsignedSource(castChain.back());
  unsigned sourceWidth = sourceInt.getWidth();
  for (CastOp castOp : castChain) {
    Type outputType =
        getElementTypeOrSelf(castOp.getOutputs().front().getType());
    bool outputUnsigned = isUnsignedOutput(castOp);
    if (!containsIntegerRange(outputType, outputUnsigned, sourceWidth,
                              sourceUnsigned))
      return false;
  }
  return true;
}

// Precision rank of a floating point type (higher == more precision). Returns
// -1 for non float types so that the float-only checks below skip integer
// casts.
//
// The rank is the significand width, which is what a down/up round trip is
// about: a narrow significand rounds every value it sees and widening it
// afterwards cannot restore the lost low bits. Deriving the rank from the type
// instead of tabulating a few named types keeps every float type on the same
// scale. A hardcoded table silently falls through to the -1 sentinel for any
// type it does not list, and hasPrecisionDownUpPattern then treats those hops
// as "not a float" and skips them -- which is exactly how `f32 -> f8E4M3FN ->
// f32` used to escape the check: fp8 was missing from the table, both hops were
// skipped, CastOpPattern folded the pair away and the fp8 quantization
// disappeared, including its saturation to +-448 and its 3-bit significand
// rounding. Ranking by width also keeps low precision types such as f6/f4 or
// the fp8 variants from ever ranking above f64.
static int getPrecisionRank(Type type) {
  auto floatType = dyn_cast<FloatType>(type);
  if (!floatType)
    return -1; // non-float type
  return static_cast<int>(floatType.getFPMantissaWidth());
}

// Helper to test for fastmath<contract> attribute.
static bool hasFastMathContract(CastOp op) {
  auto fastMathAttr = op->getAttrOfType<mlir::arith::FastMathFlagsAttr>(
      mlir::arith::FastMathFlagsAttr::name);
  if (!fastMathAttr)
    return false;

  using arith::FastMathFlags;
  FastMathFlags flags = fastMathAttr.getValue();

  return mlir::arith::bitEnumContainsAll(flags, FastMathFlags::contract);
}

// Returns true when the value affects a comparison, possibly through casts,
// view-only tensor operations, or elementwise operations.
static bool reachesCompare(Value root) {
  SmallVector<Value> worklist{root};
  llvm::SmallPtrSet<Value, 8> seen;

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;

    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (isa<CompareOp>(user))
        return true;

      if (isa<CastOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              tensor::ReshapeOp>(user)) {
        llvm::append_range(worklist, user->getResults());
        continue;
      }

      if (auto elementwise = dyn_cast<DestinationStyleOpInterface>(user)) {
        if (elementwise.isDpsInput(&use) &&
            isa<linalg::ElemwiseUnaryOp, linalg::ElemwiseBinaryOp,
                hfusion::ElemwiseUnaryOp, hfusion::ElemwiseBinaryOp>(user))
          llvm::append_range(worklist, user->getResults());
      }
    }
  }

  return false;
}

// Checks for a floating-point narrowing followed by a widening before a
// comparison. Mantissa widths cover types such as FP8 that are intentionally
// outside the generic floating-point precision-rank policy.
static bool hasLossyFloatCastChainBeforeCompare(ArrayRef<CastOp> castChain) {
  if (!reachesCompare(castChain.front()->getResult(0)))
    return false;

  bool hasNarrowing = false;
  for (CastOp castOp : llvm::reverse(castChain)) {
    auto inputType = dyn_cast<FloatType>(
        getElementTypeOrSelf(castOp.getInputs().front().getType()));
    auto outputType = dyn_cast<FloatType>(
        getElementTypeOrSelf(castOp.getOutputs().front().getType()));
    if (!inputType || !outputType)
      continue;

    if (outputType.getFPMantissaWidth() < inputType.getFPMantissaWidth() &&
        !hasFastMathContract(castOp)) {
      hasNarrowing = true;
      continue;
    }

    if (outputType.getFPMantissaWidth() > inputType.getFPMantissaWidth() &&
        hasNarrowing && !hasFastMathContract(castOp))
      return true;
  }

  return false;
}

// Check if the chain has a precision down-then-up pattern.
static bool hasPrecisionDownUpPattern(ArrayRef<CastOp> chain) {
  if (chain.size() < 2)
    return false;

  // Track if we've seen a precision decrease.
  bool hasDecreased = false;

  for (CastOp castOp : llvm::reverse(chain)) {
    Type inType = getElementTypeOrSelf(castOp.getInputs()[0].getType());
    Type outType = getElementTypeOrSelf(castOp.getOutputs()[0].getType());

    int inRank = getPrecisionRank(inType);
    int outRank = getPrecisionRank(outType);

    // Skip if not float-to-float cast.
    if (inRank < 0 || outRank < 0)
      continue;

    if (outRank < inRank) {
      // Precision decrease.
      hasDecreased = true;
    } else if (outRank > inRank && hasDecreased) {
      // Precision increase after a decrease - this is the pattern we're
      // looking for.
      return true;
    }
  }
  return false;
}

// Check if a cast is a precision upcast (safe, no precision loss).
static bool isPrecisionUpcast(CastOp op) {
  Type inType = getElementTypeOrSelf(op.getInputs()[0].getType());
  Type outType = getElementTypeOrSelf(op.getOutputs()[0].getType());
  int inRank = getPrecisionRank(inType);
  int outRank = getPrecisionRank(outType);
  // Precision upcast means output has higher or equal precision.
  return inRank >= 0 && outRank >= 0 && outRank >= inRank;
}

// Check if all casts in the chain have fastmath contract. Precision upcasts are
// allowed without fastmath contract since they are safe and do not cause
// precision loss.
static bool allHaveFastMathContract(ArrayRef<CastOp> chain) {
  for (CastOp op : chain) {
    if (isPrecisionUpcast(op))
      continue;
    if (!hasFastMathContract(op))
      return false;
  }
  return true;
}

// Why a cast chain must not be folded away. `None` means the composition is
// provably the identity and the chain can be removed.
enum class CastChainBlockReason {
  None,
  IntegerDomainNarrowing,
  CrossDomainWithoutIntegrality,
  FloatPrecisionLoss,
};

// Only referenced by the LLVM_DEBUG diagnostic below, which is compiled out in
// release builds.
[[maybe_unused]] static StringRef
stringifyCastChainBlockReason(CastChainBlockReason reason) {
  switch (reason) {
  case CastChainBlockReason::None:
    return "None";
  case CastChainBlockReason::IntegerDomainNarrowing:
    return "IntegerDomainNarrowing";
  case CastChainBlockReason::CrossDomainWithoutIntegrality:
    return "CrossDomainWithoutIntegrality";
  case CastChainBlockReason::FloatPrecisionLoss:
    return "FloatPrecisionLoss";
  }
  llvm_unreachable("unknown CastChainBlockReason");
}

// Single entry point for the "may this cast chain be folded away?" decision.
// `castChain.front()` is the outermost cast that is about to be removed and the
// remaining casts produce its input. Whenever a new cast kind or scenario needs
// to block the fold, add a rule here together with a lit regression test
// instead of duplicating the check at the call site.
static CastChainBlockReason
getCastChainBlockReason(ArrayRef<CastOp> castChain) {
  if (castChain.empty())
    return CastChainBlockReason::None;

  Type sourceType = getCastChainSourceType(castChain);

  if (isa<IntegerType>(sourceType)) {
    // Integer source. If any hop is saturating or crosses the int/float
    // boundary, width alone cannot describe the conversion: use the exact
    // value-range test. Otherwise the chain is pure integer truncation and
    // the bit-width test is both exact and cheaper.
    if (hasSaturatingCast(castChain) || crossesIntegerDomain(castChain)) {
      if (!isRangePreservingCastChain(castChain))
        return CastChainBlockReason::IntegerDomainNarrowing;
      return CastChainBlockReason::None;
    }
    if (!isValuePreservingCastChain(castChain))
      return CastChainBlockReason::IntegerDomainNarrowing;
    return CastChainBlockReason::None;
  }

  // Floating point source: crossing the integer domain loses the fraction and
  // the exponent range, so keep the chain. Pure float chains keep the existing
  // precision policy.
  if (crossesIntegerDomain(castChain))
    return CastChainBlockReason::CrossDomainWithoutIntegrality;
  if (hasLossyFloatCastChainBeforeCompare(castChain))
    return CastChainBlockReason::FloatPrecisionLoss;
  if (hasPrecisionDownUpPattern(castChain) &&
      !allHaveFastMathContract(castChain))
    return CastChainBlockReason::FloatPrecisionLoss;
  return CastChainBlockReason::None;
}
struct CastOpPattern : public OpRewritePattern<CastOp> {
  // Return the cast op that defines all inputs of the given op, skipping
  // tensor reshape operations. The skipped operations are recorded so that the
  // chain can be rebuilt with the pre-cast element type when necessary.
  static CastOp getInputCast(CastOp castOp,
                             SmallVector<Operation *> &reshapes) {
    auto value = castOp.getInputs().front();
    while (auto *defOp = value.getDefiningOp()) {
      if (auto inputCastOp = dyn_cast<CastOp>(defOp)) {
        return inputCastOp;
      }

      if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
        reshapes.push_back(defOp);
        value = expandOp.getSrc();
        continue;
      }
      if (auto collapseOp = dyn_cast<tensor::CollapseShapeOp>(defOp)) {
        reshapes.push_back(defOp);
        value = collapseOp.getSrc();
        continue;
      }
      if (auto reshapeOp = dyn_cast<tensor::ReshapeOp>(defOp)) {
        reshapes.push_back(defOp);
        // The data operand is operand zero; the shape operand must not be
        // traversed as part of the cast chain.
        value = reshapeOp.getSource();
        continue;
      }
      return {};
    }
    return {};
  }

  // Rebuild a transparent reshape op using the source value and its element
  // type.
  static Value buildReshapeTo(Operation *reshapeTo, Value source,
                              PatternRewriter &rewriter) {

    auto elementType = getElementTypeOrSelf(source);
    auto resultType =
        cast<ShapedType>(reshapeTo->getResult(0).getType()).clone(elementType);
    if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(reshapeTo))
      return rewriter.create<tensor::ExpandShapeOp>(
          reshapeTo->getLoc(), resultType, source,
          expandOp.getReassociationIndices());
    if (auto collapseOp = dyn_cast<tensor::CollapseShapeOp>(reshapeTo))
      return rewriter.create<tensor::CollapseShapeOp>(
          reshapeTo->getLoc(), resultType, source,
          collapseOp.getReassociationIndices());
    if (auto reshapeOp = dyn_cast<tensor::ReshapeOp>(reshapeTo))
      return rewriter.create<tensor::ReshapeOp>(reshapeTo->getLoc(), resultType,
                                                source, reshapeOp.getShape());
    return {};
  }

public:
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp castOp,
                                PatternRewriter &rewriter) const final {
    if (isOpTriviallyDead(castOp)) {
      rewriter.eraseOp(castOp);
      return success();
    }

    // Traverse the chain of input cast ops to see if an op with the same
    // input types can be found.
    SmallVector<CastOp> castChain;
    SmallVector<Operation *> reshapes;
    CastOp nextCast = castOp;
    while (nextCast) {
      // In total cast chain, if one cast of chain has the same type input and
      // output, it should always represent an intended change in value, which
      // means it couldn't be erased. So cast chain must be split at this point
      if (nextCast.getInputs().getTypes() == nextCast.getResultTypes())
        break;

      castChain.push_back(nextCast);

      if (getElementTypeOrSelf(nextCast.getInputs().front().getType()) ==
          getElementTypeOrSelf(castOp.getResults().front().getType())) {
        // Found a cast where the input types match the output types of the
        // matched op. We can directly use those inputs and the matched op can
        // be removed, but only when the whole chain composes to the identity
        // (see getCastChainBlockReason for the rules).
        if (CastChainBlockReason reason = getCastChainBlockReason(castChain);
            reason != CastChainBlockReason::None) {
          LLVM_DEBUG(llvm::dbgs()
                     << "keep cast chain, blocked by "
                     << stringifyCastChainBlockReason(reason) << "\n");
          break;
        }

        if (reshapes.empty()) {
          rewriter.replaceOp(castOp, nextCast.getInputs());
        } else {
          Value replacement = nextCast.getInputs().front();
          for (auto *reshapeTo : llvm::reverse(reshapes))
            replacement = buildReshapeTo(reshapeTo, replacement, rewriter);
          rewriter.replaceOp(castOp, replacement);
        }
        return success();
      }
      nextCast = getInputCast(nextCast, reshapes);
    }

    return failure();
  }
};

inline bool isSimpleCastOp(CastOp op) {
  return op.getOutputs()[0].getDefiningOp<mlir::tensor::EmptyOp>();
}

// ---------------------------------------------------------------------------
// Loop cast hoisting guard
//
// LoopedCastOpPattern hoists the entry cast of a loop-carried value in front
// of the scf.for and sinks the exit cast behind it, so the carried value
// stays in the body type across iterations. Before the rewrite every
// iteration sends the value through `cast(carried -> body) ... cast(body ->
// carried)`; the deleted rounding is unobservable only when the value
// survives that back-edge round trip unchanged, whose type-level requirement
// is that the carried element type can represent every value of the in-loop
// element type. A narrower carried type rounds on every iteration: a bf16
// accumulator updated in f32 loses one rounding per iteration and drifts
// against the per-iteration-bf16 reference. Mantissa width alone is not
// enough: f16 carries more mantissa but far less exponent range than bf16,
// so neither of the two represents the other exactly.
//
// fastmath<contract> on the casts is not permission for this rewrite.
// Contraction licenses fusing adjacent floating point operations (FMA
// formation), not dropping a rounding on the loop back edge, and the body
// operations carry no such flag anyway. Same-type casts stay inside the loop
// as well: like the chain split in CastOpPattern, a cast with identical
// input and output type represents an intended change in value (e.g. a rint
// rounding).
// ---------------------------------------------------------------------------

// Type-level capacity check for the loop back edge `body -> carried -> body`
// (compute_ty -> arg_ty -> compute_ty): true when every value of the in-loop
// element type is exactly representable in the carried element type and the
// two types differ (same-type casts are intentional value changes, see
// above). This inspects types only, not the concrete cast attributes
// (saturation, signedness), so it is a necessary condition for the hoist,
// not a proof that the concrete cast pair or the rewrite as a whole
// preserves values.
static bool canRepresentLoopBodyTypeWithoutLoss(Type carried, Type body) {
  if (carried == body)
    return false;
  if (auto carriedFloat = dyn_cast<FloatType>(carried)) {
    auto bodyFloat = dyn_cast<FloatType>(body);
    if (!bodyFloat)
      return false;
    auto exponentWidth = [](FloatType type) {
      return type.getIntOrFloatBitWidth() - type.getFPMantissaWidth();
    };
    return carriedFloat.getFPMantissaWidth() >=
               bodyFloat.getFPMantissaWidth() &&
           exponentWidth(carriedFloat) >= exponentWidth(bodyFloat);
  }
  if (auto carriedInt = dyn_cast<IntegerType>(carried)) {
    auto bodyInt = dyn_cast<IntegerType>(body);
    return bodyInt && carriedInt.getWidth() >= bodyInt.getWidth();
  }
  return false;
}

// TODO: share one value-preservation analysis with the cast-chain folding
// above. It should answer whether an abstract sequence of casts preserves
// the source value, taking the concrete CastOps in execution order so that
// type, saturation, and signedness attributes are all visible, without
// requiring the casts to be SSA-connected; the loop back edge would pass
// {exitCast, entryCast}, i.e. `body -> carried -> body`. The width-only
// integer comparison above does not cover all attribute combinations, and
// getCastChainBlockReason() mixes in the contract/matmul escape policy, so
// neither serves as a strict identity proof today; separate the pure
// semantic check from that policy when unifying.

struct LoopedCastOpPattern : public OpRewritePattern<CastOp> {
public:
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp castOp,
                                PatternRewriter &rewriter) const final {
    if (!isSafeToSimplifyCast(castOp) || !isSimpleCastOp(castOp)) {
      return failure();
    }

    // Verify that castop is in for loop
    if (!isa<scf::ForOp>(castOp->getParentOp()))
      return failure();
    scf::ForOp parentFor = llvm::cast<scf::ForOp>(castOp->getParentOp());
    assert(parentFor.getRegion().hasOneBlock());
    unsigned iterArgIdx = 0;

    // Verify that an iter_arg is only used in this cast
    Value castSrc = castOp.getInputs().front();
    if (!castSrc.hasOneUse())
      return failure();
    if (auto *iter = llvm::find(parentFor.getRegionIterArgs(), castSrc);
        iter != parentFor.getRegionIterArgs().end())
      iterArgIdx = static_cast<unsigned>(
          std::distance(parentFor.getRegionIterArgs().begin(), iter));
    else
      return failure();

    // Get the yield op and yielded value of this for loop
    assert(
        isa<scf::YieldOp>(parentFor.getRegion().getBlocks().front().back()) &&
        "For loop doesn't terminates with yieldOp");
    scf::YieldOp yieldOp =
        cast<scf::YieldOp>(parentFor.getRegion().getBlocks().front().back());
    assert(yieldOp.getNumOperands() > iterArgIdx &&
           "Yielded value num doesn't match loop's iter_arg num");
    Value yieldedValue = yieldOp.getResults()[iterArgIdx];
    assert(yieldedValue.getType() == castSrc.getType() &&
           "Yielded value type doesn't match loop's iter_arg type");

    // Verify that the yielded value is produced with another cast with source
    // types equal to current target types
    CastOp lastCast = yieldedValue.getDefiningOp<CastOp>();
    if (!lastCast || lastCast == castOp || !isSimpleCastOp(lastCast))
      return failure();
    if (castOp->getResultTypes() != lastCast.getInputs().getTypes())
      return failure();

    // The rewrite deletes the per-iteration rounding to the carried element
    // type on the loop back edge. That is unobservable only when the carried
    // element type can represent every value of the in-loop element type;
    // see the loop cast hoisting guard above for why fastmath<contract>
    // does not license the lossy case.
    //
    // TODO: zero-trip loops. The check below covers only the deleted back
    // edge (exitCast -> entryCast); when the loop runs at least once, the
    // first entry cast and the final exit cast still both execute. A loop
    // that runs zero times used to return the initializer directly, but
    // after the hoist the initializer goes through entryCast -> exitCast,
    // the opposite-direction round trip, which may change the value (an f32
    // initializer converted through bf16 and back to f32 is not necessarily
    // preserved). Either prove the loop executes at least once, or prove
    // the initializer's entryCast -> exitCast round trip separately.
    if (!canRepresentLoopBodyTypeWithoutLoss(
            getElementTypeOrSelf(castSrc),
            getElementTypeOrSelf(castOp.getResults().front())))
      return failure();

    // Check that the exit cast's result is only used by the yield op inside
    // the loop. If there are other uses (e.g., tensor.extract_slice), moving
    // it after the loop would violate dominance.
    for (auto &use : lastCast->getResult(0).getUses()) {
      if (use.getOwner() != yieldOp)
        return failure();
    }

    // do moving

    // move current cast before the for loop, using init value of iter_arg as
    // src
    rewriter.moveOpBefore(castOp, parentFor);
    rewriter.setInsertionPoint(castOp);
    Operation *castOutput = castOp.getOutputs()[0].getDefiningOp();
    assert(castOutput && "Cast op output is null!");
    mlir::tensor::EmptyOp buffer =
        cast<mlir::tensor::EmptyOp>(rewriter.clone(*castOutput));
    rewriter.replaceAllUsesWith(castOp->getResults(),
                                parentFor.getRegionIterArg(iterArgIdx));
    rewriter.modifyOpInPlace(castOp, [&]() {
      castOp.getOutputsMutable()[0].set(buffer.getResult());
      castOp.getInputsMutable()[0].set(parentFor.getInitArgs()[iterArgIdx]);
    });

    // update yieldop to yield src of last cast
    rewriter.modifyOpInPlace(yieldOp, [&]() {
      yieldOp.getResultsMutable()[iterArgIdx].set(lastCast.getInputs()[0]);
    });

    // move last cast after the for loop. using forOp result as src
    rewriter.moveOpAfter(lastCast, parentFor);
    rewriter.setInsertionPoint(lastCast);
    Operation *lastCastOp = lastCast.getOutputs()[0].getDefiningOp();
    assert(lastCastOp && "Last cast op is null!");
    buffer = cast<mlir::tensor::EmptyOp>(rewriter.clone(*lastCastOp));
    rewriter.replaceAllUsesWith(parentFor.getResult(iterArgIdx),
                                lastCast.getResults());
    rewriter.modifyOpInPlace(lastCast, [&]() {
      lastCast.getOutputsMutable()[0].set(buffer.getResult());
      lastCast.getInputsMutable()[0].set(parentFor.getResult(iterArgIdx));
    });

    // update for op with new iter_arg type equal to casted type
    rewriter.modifyOpInPlace(parentFor, [&]() {
      parentFor.getRegionIterArg(iterArgIdx)
          .setType(castOp->getResultTypes()[0]);
      parentFor.getInitArgsMutable()[iterArgIdx].set(castOp->getResults()[0]);
      parentFor.getResult(iterArgIdx).setType(castOp->getResultTypes()[0]);
    });

    return llvm::success();
  }
};

struct TransposeOpPattern : public OpRewritePattern<linalg::TransposeOp> {
public:
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::TransposeOp transOp,
                                PatternRewriter &rewriter) const final {
    if (isOpTriviallyDead(transOp)) {
      rewriter.eraseOp(transOp);
      return success();
    }

    // Initialize baseline as golden for simulation result comparison
    SmallVector<int64_t> base(transOp.getPermutation().size());
    for (size_t i = 0; i < base.size(); ++i)
      base[i] = static_cast<int>(i);

    // Helper function simulating permutations on input data
    auto simulate = [](const ArrayRef<int64_t> input,
                       const ArrayRef<int64_t> permutation) {
      assert(input.size() == permutation.size());
      SmallVector<int64_t> res(permutation.size());
      for (const auto [i, v] : llvm::enumerate(permutation))
        res[v] = input[i];
      return res;
    };

    SmallVector<int64_t> sim(base);
    // Bottom-up searching the chain of transpose ops
    linalg::TransposeOp nextTransOp = transOp;
    while (nextTransOp) {
      sim = simulate(sim, nextTransOp.getPermutation());
      if (sim == base) {
        rewriter.replaceOp(transOp, {nextTransOp.getInput()});
        return success();
      }
      nextTransOp = nextTransOp.getInput().getDefiningOp<linalg::TransposeOp>();
    }

    return failure();
  }
};

bool isConstOne(Value v) {
  auto type = getElementTypeOrSelf(v);
  if (isa<FloatType>(type)) {
    if (matchPattern(v, m_OneFloat())) {
      return true;
    }
  } else if (type.isIntOrIndex()) {
    if (matchPattern(v, m_One())) {
      return true;
    }
  }

  auto defineOp = v.getDefiningOp();
  if (!defineOp) {
    return false;
  }

  auto resIndx = cast<OpResult>(v).getResultNumber();
  if (auto fillOp = dyn_cast<linalg::FillOp>(defineOp)) {
    return isConstOne(fillOp.getOperand(resIndx));
  } else if (auto castOp = dyn_cast<hfusion::CastOp>(defineOp)) {
    return isConstOne(castOp.getOperand(resIndx));
  }

  return false;
}

bool isConstZero(Value v) {
  auto type = getElementTypeOrSelf(v);
  if (isa<FloatType>(type)) {
    if (matchPattern(v, m_PosZeroFloat()) ||
        matchPattern(v, m_NegZeroFloat())) {
      return true;
    }
  } else if (type.isIntOrIndex()) {
    if (matchPattern(v, m_Zero())) {
      return true;
    }
  }

  auto defineOp = v.getDefiningOp();
  if (!defineOp) {
    return false;
  }

  auto resIndx = cast<OpResult>(v).getResultNumber();
  if (auto fillOp = dyn_cast<linalg::FillOp>(defineOp)) {
    return isConstZero(fillOp.getOperand(resIndx));
  } else if (auto castOp = dyn_cast<hfusion::CastOp>(defineOp)) {
    return isConstZero(castOp.getOperand(resIndx));
  }

  return false;
}

/// Return true when zero folding on \p op must use the strict value-exact
/// predicate rather than the historical isConstZero() check. Only Ascend950
/// adopts the strict predicate; other targets keep their existing IR.
static bool usesStrictZeroFold(Operation *op) {
  auto moduleOp = op->getParentOfType<ModuleOp>();
  return moduleOp && hacc::utils::isAscend950(moduleOp);
}

template <typename AddOP>
LogicalResult simplifyAdd(PatternRewriter &rewriter, AddOP addOp) {
  if (!usesStrictZeroFold(addOp)) {
    if (isConstZero(addOp.getOperand(0))) {
      rewriter.replaceOp(addOp, addOp.getOperand(1));
      return success();
    }
    if (isConstZero(addOp.getOperand(1))) {
      rewriter.replaceOp(addOp, addOp.getOperand(0));
      return success();
    }
    return failure();
  }
  if (!addOp.hasPureTensorSemantics() || addOp->getNumResults() != 1)
    return failure();
  // The surviving operand must already have the result type: implicit
  // promotion and scalar broadcasting have to stay explicit.
  Type resultType = addOp->getResult(0).getType();
  if (addOp.getOperand(1).getType() == resultType &&
      utils::isIdentityZeroOperand(addOp.getOperand(0), resultType,
                                   /*isAdd=*/true)) {
    rewriter.replaceOp(addOp, addOp.getOperand(1));
    return success();
  }
  if (addOp.getOperand(0).getType() == resultType &&
      utils::isIdentityZeroOperand(addOp.getOperand(1), resultType,
                                   /*isAdd=*/true)) {
    rewriter.replaceOp(addOp, addOp.getOperand(0));
    return success();
  }
  return failure();
}

template <typename SubOP>
LogicalResult simplifySub(PatternRewriter &rewriter, SubOP subOp) {
  if (!usesStrictZeroFold(subOp)) {
    if (isConstZero(subOp.getOperand(1))) {
      rewriter.replaceOp(subOp, subOp.getOperand(0));
      return success();
    }
    return failure();
  }
  if (!subOp.hasPureTensorSemantics() || subOp->getNumResults() != 1)
    return failure();
  // `x - +0.0` and `x - 0` are identities; a signed zero or a promoted scalar
  // is not, and the surviving operand must already have the result type.
  Type resultType = subOp->getResult(0).getType();
  if (subOp.getOperand(0).getType() == resultType &&
      utils::isIdentityZeroOperand(subOp.getOperand(1), resultType,
                                   /*isAdd=*/false)) {
    rewriter.replaceOp(subOp, subOp.getOperand(0));
    return success();
  }
  return failure();
}

template <typename DivOP>
LogicalResult simplifyDiv(PatternRewriter &rewriter, DivOP divOp) {
  if (isConstOne(divOp.getOperand(1))) {
    rewriter.replaceOp(divOp, divOp.getOperand(0));
    return success();
  }
  return failure();
}

template <typename MulOP>
LogicalResult simplifyMul(PatternRewriter &rewriter, MulOP mulOp) {
  if (isConstOne(mulOp.getOperand(0))) {
    rewriter.replaceOp(mulOp, mulOp.getOperand(1));
    return success();
  }

  if (isConstOne(mulOp.getOperand(1))) {
    rewriter.replaceOp(mulOp, mulOp.getOperand(0));
    return success();
  }
  return failure();
}

template <typename BINOP>
struct ElemBinaryPattern : public OpRewritePattern<BINOP> {
public:
  using OpRewritePattern<BINOP>::OpRewritePattern;
  LogicalResult matchAndRewrite(BINOP binaryOp,
                                PatternRewriter &rewriter) const final {
    auto binaryFunc = binaryOp.getFun();
    if constexpr (std::is_same_v<BINOP, linalg::ElemwiseBinaryOp>) {
      if (binaryFunc == linalg::BinaryFn::add) {
        return simplifyAdd<BINOP>(rewriter, binaryOp);
      }

      if (binaryFunc == linalg::BinaryFn::mul) {
        return simplifyMul<BINOP>(rewriter, binaryOp);
      }

      if (binaryFunc == linalg::BinaryFn::sub) {
        return simplifySub<BINOP>(rewriter, binaryOp);
      }

      if (binaryFunc == linalg::BinaryFn::div) {
        return simplifyDiv<BINOP>(rewriter, binaryOp);
      }
    }

    if constexpr (std::is_same_v<BINOP, hfusion::ElemwiseBinaryOp>) {
      if (binaryFunc == hfusion::BinaryFn::vxor) {
        // only deel with x vxor 0xff...
        return simplifyVxorToVnot(rewriter, binaryOp);
      }
    }

    return failure();
  }
};

/// Match two memref.copy ops from the same source with stride-2 access and
/// consecutive offsets (offset, offset+1), and replace them with a single
/// contiguous copy followed by two hfusion::DeinterleaveOp.
///
/// Before:
///   %rc0 = memref.reinterpret_cast %src offset[X] sizes[N] strides[2]
///   memref.copy (subview of %rc0) -> %alloc0
///   %t0 = bufferization.to_tensor %alloc0
///   %rc1 = memref.reinterpret_cast %src offset[X+1] sizes[N] strides[2]
///   memref.copy (subview of %rc1) -> %alloc1
///   %t1 = bufferization.to_tensor %alloc1
///
/// After:
///   %rc = memref.reinterpret_cast %src offset[X] sizes[2*N] strides[1]
///   memref.copy (subview of %rc) -> %merged_alloc
///   %t = bufferization.to_tensor %merged_alloc
///   %t0 = hfusion.deinterleave %t channel<0>
///   %t1 = hfusion.deinterleave %t channel<1>
struct MergeConsecutiveCopiesPattern : public OpRewritePattern<memref::CopyOp> {
public:
  using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const final {
    // Match: source is subview of reinterpret_cast with stride 2
    auto srcSubview = copyOp.getSource().getDefiningOp<memref::SubViewOp>();
    if (!srcSubview)
      return failure();
    auto reintCast =
        srcSubview.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!reintCast)
      return failure();

    // Check stride is 2
    auto strides = reintCast.getStaticStrides();
    if (strides.size() != 1 || strides[0] != 2)
      return failure();

    // Get the source memref and offset
    Value srcMemref = reintCast.getSource();
    auto offsets = reintCast.getMixedOffsets();
    if (offsets.size() != 1)
      return failure();
    Value offset0 = offsets[0].dyn_cast<Value>();
    if (!offset0)
      return failure();

    // Get static sizes from reinterpret_cast
    auto sizes = reintCast.getStaticSizes();
    if (sizes.size() != 1 || ShapedType::isDynamic(sizes[0]))
      return failure();
    int64_t N = sizes[0];

    // Dest must be an alloc
    auto dstSubview = copyOp.getTarget().getDefiningOp<memref::SubViewOp>();
    if (!dstSubview)
      return failure();
    auto alloc0 = dstSubview.getSource().getDefiningOp<memref::AllocOp>();
    if (!alloc0)
      return failure();

    // Find the to_tensor user of alloc0
    bufferization::ToTensorOp toTensor0 = nullptr;
    for (auto *user : alloc0.getResult().getUsers()) {
      if (auto tt = dyn_cast<bufferization::ToTensorOp>(user)) {
        toTensor0 = tt;
        break;
      }
    }
    if (!toTensor0)
      return failure();

    // Now find the sibling copy with offset+1
    // Look for another reinterpret_cast of the same source in the same block
    Block *block = copyOp->getBlock();
    memref::CopyOp siblingCopy = nullptr;
    memref::ReinterpretCastOp siblingReintCast = nullptr;
    memref::SubViewOp siblingSrcSubview = nullptr;
    memref::SubViewOp siblingDstSubview = nullptr;
    memref::AllocOp alloc1 = nullptr;
    bufferization::ToTensorOp toTensor1 = nullptr;

    for (auto &op : *block) {
      auto candidate = dyn_cast<memref::CopyOp>(&op);
      if (!candidate || candidate == copyOp)
        continue;

      auto candSrcSv = candidate.getSource().getDefiningOp<memref::SubViewOp>();
      if (!candSrcSv)
        continue;
      auto candRC =
          candSrcSv.getSource().getDefiningOp<memref::ReinterpretCastOp>();
      if (!candRC || candRC.getSource() != srcMemref)
        continue;

      // Check stride is 2
      auto candStrides = candRC.getStaticStrides();
      if (candStrides.size() != 1 || candStrides[0] != 2)
        continue;

      // Check same sizes
      auto candSizes = candRC.getStaticSizes();
      if (candSizes.size() != 1 || candSizes[0] != N)
        continue;

      // Check offset is offset0 + 1
      auto candOffsets = candRC.getMixedOffsets();
      if (candOffsets.size() != 1)
        continue;
      Value candOffset = candOffsets[0].dyn_cast<Value>();
      if (!candOffset)
        continue;

      // Check candOffset = offset0 + 1 (via arith.addi)
      auto addiOp = candOffset.getDefiningOp<arith::AddIOp>();
      if (!addiOp)
        continue;
      bool isOffsetPlusOne = false;
      for (auto [lhs, rhs] : {std::pair(addiOp.getLhs(), addiOp.getRhs()),
                              std::pair(addiOp.getRhs(), addiOp.getLhs())}) {
        if (lhs != offset0)
          continue;
        APInt constVal;
        if (matchPattern(rhs, m_ConstantInt(&constVal)) &&
            constVal.getSExtValue() == 1) {
          isOffsetPlusOne = true;
          break;
        }
      }
      if (!isOffsetPlusOne)
        continue;

      // Check dest is subview of alloc
      auto candDstSv = candidate.getTarget().getDefiningOp<memref::SubViewOp>();
      if (!candDstSv)
        continue;
      auto candAlloc = candDstSv.getSource().getDefiningOp<memref::AllocOp>();
      if (!candAlloc)
        continue;

      // Find to_tensor of this alloc
      bufferization::ToTensorOp candToTensor = nullptr;
      for (auto *user : candAlloc.getResult().getUsers()) {
        if (auto tt = dyn_cast<bufferization::ToTensorOp>(user)) {
          candToTensor = tt;
          break;
        }
      }
      if (!candToTensor)
        continue;

      siblingCopy = candidate;
      siblingReintCast = candRC;
      siblingSrcSubview = candSrcSv;
      siblingDstSubview = candDstSv;
      alloc1 = candAlloc;
      toTensor1 = candToTensor;
      break;
    }

    if (!siblingCopy)
      return failure();

    // Now build the merged version
    // Insert before the earlier of the two copy ops
    Operation *firstOp = copyOp->isBeforeInBlock(siblingCopy)
                             ? copyOp.getOperation()
                             : siblingCopy.getOperation();
    rewriter.setInsertionPoint(firstOp);
    Location loc = copyOp.getLoc();
    auto elemType = cast<MemRefType>(alloc0.getType()).getElementType();

    // Create merged alloc with 2*N elements
    int64_t mergedN = 2 * N;
    auto mergedAllocType = MemRefType::get({mergedN}, elemType);
    auto mergedAlloc = rewriter.create<memref::AllocOp>(loc, mergedAllocType);

    // Create reinterpret_cast with stride 1 and size 2*N
    auto mergedRCType =
        MemRefType::get({mergedN}, elemType,
                        StridedLayoutAttr::get(rewriter.getContext(),
                                               ShapedType::kDynamic, {1}));
    auto mergedRC = rewriter.create<memref::ReinterpretCastOp>(
        loc, mergedRCType, srcMemref, OpFoldResult(offset0),
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(mergedN)},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});

    // Get the dynamic copy size: 2 * %15 (the subview size)
    // The subview sizes from the original: srcSubview has dynamic size
    auto srcSvSizes = srcSubview.getMixedSizes();
    if (srcSvSizes.size() != 1)
      return failure();
    Value dynSize = srcSvSizes[0].dyn_cast<Value>();
    if (!dynSize)
      return failure();

    // Compute 2 * dynSize
    Value two = rewriter.create<arith::ConstantIndexOp>(loc, 2);
    Value mergedDynSize = rewriter.create<arith::MulIOp>(loc, dynSize, two);

    // Handle the fill-zero logic: the original allocs may be filled inside
    // a scf.if block. Find and replicate for the merged alloc.
    for (auto *user : alloc0.getResult().getUsers()) {
      auto fillOp = dyn_cast<linalg::FillOp>(user);
      if (!fillOp)
        continue;
      auto *parentOp = fillOp->getParentOp();
      if (auto ifOp = dyn_cast<scf::IfOp>(parentOp)) {
        // Fill is inside a scf.if - create a new scf.if with same condition
        auto newIf = rewriter.create<scf::IfOp>(loc, ifOp.getCondition(),
                                                /*withElseRegion=*/false);
        for (auto attr : ifOp->getAttrs())
          newIf->setAttr(attr.getName(), attr.getValue());
        rewriter.setInsertionPointToStart(&newIf.getThenRegion().front());
        rewriter.create<linalg::FillOp>(loc, fillOp.getInputs(),
                                        ValueRange{mergedAlloc});
        rewriter.setInsertionPointAfter(newIf);
      } else {
        // Fill is directly in the block
        rewriter.create<linalg::FillOp>(loc, fillOp.getInputs(),
                                        ValueRange{mergedAlloc});
      }
      break;
    }

    // Create subviews for the merged copy
    auto mergedSrcSvType =
        MemRefType::get({ShapedType::kDynamic}, elemType,
                        StridedLayoutAttr::get(rewriter.getContext(),
                                               ShapedType::kDynamic, {1}));
    SmallVector<OpFoldResult> svOffsets = {rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> svSizes = {OpFoldResult(mergedDynSize)};
    SmallVector<OpFoldResult> svStrides = {rewriter.getIndexAttr(1)};
    auto mergedSrcSubview = rewriter.create<memref::SubViewOp>(
        loc, mergedSrcSvType, mergedRC, svOffsets, svSizes, svStrides);

    auto mergedDstSvType =
        MemRefType::get({ShapedType::kDynamic}, elemType,
                        StridedLayoutAttr::get(rewriter.getContext(), 0, {1}));
    auto mergedDstSubview = rewriter.create<memref::SubViewOp>(
        loc, mergedDstSvType, mergedAlloc, svOffsets, svSizes, svStrides);

    // Create the merged copy
    rewriter.create<memref::CopyOp>(loc, mergedSrcSubview, mergedDstSubview);

    // Create to_tensor on merged alloc
    auto mergedTensorType = RankedTensorType::get({mergedN}, elemType);
    auto mergedToTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, mergedTensorType, mergedAlloc, /*restrict=*/true,
        /*writable=*/true);

    // Create DeinterleaveOp for channel 0 (even elements -> replaces toTensor0)
    auto outputTensorType = RankedTensorType::get({N}, elemType);
    auto deinterleave0 = rewriter.create<hfusion::DeinterleaveOp>(
        loc, TypeRange{outputTensorType}, mergedToTensor.getResult(),
        rewriter.getI64IntegerAttr(0));

    // Create DeinterleaveOp for channel 1 (odd elements -> replaces toTensor1)
    auto deinterleave1 = rewriter.create<hfusion::DeinterleaveOp>(
        loc, TypeRange{outputTensorType}, mergedToTensor.getResult(),
        rewriter.getI64IntegerAttr(1));

    // Replace uses
    rewriter.replaceOp(toTensor0, deinterleave0.getOutput());
    rewriter.replaceOp(toTensor1, deinterleave1.getOutput());

    // Erase old copy ops (they have no results, safe to erase)
    rewriter.eraseOp(siblingCopy);
    rewriter.eraseOp(copyOp);

    // Erase subviews that are now dead
    if (siblingSrcSubview->use_empty())
      rewriter.eraseOp(siblingSrcSubview);
    if (srcSubview->use_empty())
      rewriter.eraseOp(srcSubview);
    if (siblingDstSubview->use_empty())
      rewriter.eraseOp(siblingDstSubview);
    if (dstSubview->use_empty())
      rewriter.eraseOp(dstSubview);
    if (siblingReintCast->use_empty())
      rewriter.eraseOp(siblingReintCast);
    if (reintCast->use_empty())
      rewriter.eraseOp(reintCast);

    // Erase old scf.if fills and allocs
    auto eraseAllocAndFills = [&](memref::AllocOp alloc) {
      SmallVector<Operation *> toErase;
      for (auto *user : alloc.getResult().getUsers()) {
        if (auto fillOp = dyn_cast<linalg::FillOp>(user))
          toErase.push_back(fillOp);
      }
      for (auto *op : toErase) {
        auto *parentOp = op->getParentOp();
        rewriter.eraseOp(op);
        // If the parent scf.if is now empty, erase it too
        if (auto ifOp = dyn_cast_or_null<scf::IfOp>(parentOp)) {
          if (ifOp.getThenRegion().front().without_terminator().empty() &&
              ifOp.getResults().empty())
            rewriter.eraseOp(ifOp);
        }
      }
      if (alloc->use_empty())
        rewriter.eraseOp(alloc);
    };
    eraseAllocAndFills(alloc0);
    eraseAllocAndFills(alloc1);

    return success();
  }
};

/// Linearize a tree of integer `linalg.elemwise_binary<add>` into its leaf
/// multiset and re-emit repeated leaves as an `elemwise_binary<mul>`:
///
///   a + a + ... + a  (k times) + b + ...   ->   k*a + b + ...
///
/// Valid only for wrap-around integer arithmetic (invalid for floats)
///
/// TODO optimize k*a + a -> (k + 1) * a, and even realize more universal
/// mathematical expression folding optimization.
struct CollapseElemwiseAddTreeToMul
    : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp root,
                                PatternRewriter &rewriter) const override {
    if (root.getFun() != linalg::BinaryFn::add ||
        !root.hasPureTensorSemantics() || root->getNumResults() != 1)
      return failure();
    auto tensorTy = dyn_cast<RankedTensorType>(root->getResult(0).getType());
    if (!tensorTy || !tensorTy.hasStaticShape() ||
        !isa<IntegerType>(tensorTy.getElementType()))
      return failure();
    // It will be processed when its user traverses it.
    if (root->getResult(0).hasOneUse())
      if (auto user = dyn_cast<linalg::ElemwiseBinaryOp>(
              *root->getResult(0).getUsers().begin()))
        if (user.getFun() == linalg::BinaryFn::add &&
            llvm::is_contained(user.getInputs(), root->getResult(0)))
          return failure();

    auto isAbsorbableAdd = [&](Value v) -> linalg::ElemwiseBinaryOp {
      if (auto e = v.getDefiningOp<linalg::ElemwiseBinaryOp>())
        if (e.getFun() == linalg::BinaryFn::add && v.hasOneUse() &&
            e->getResult(0).getType() == tensorTy)
          return e;
      return {};
    };
    // Now it is a root node, optimize it.
    // 1. Linearize the add.
    llvm::MapVector<Value, int64_t> leafCounts;
    SmallVector<linalg::ElemwiseBinaryOp> removeOp;
    SmallVector<linalg::ElemwiseBinaryOp> worklist{root};
    while (!worklist.empty()) {
      linalg::ElemwiseBinaryOp cur = worklist.pop_back_val();
      if (cur != root)
        removeOp.push_back(cur);
      for (Value in : cur.getInputs()) {
        if (linalg::ElemwiseBinaryOp child = isAbsorbableAdd(in))
          worklist.push_back(child);
        else
          ++leafCounts[in]; // Cannot be folded.
      }
    }
    if (llvm::none_of(leafCounts, [](auto &kv) { return kv.second >= 2; }))
      return failure();

    // 2. Rewrite.
    Type elemTy = tensorTy.getElementType();
    unsigned width = elemTy.getIntOrFloatBitWidth();
    Location loc = root.getLoc();
    auto emptyInit = [&]() -> Value {
      return rewriter.create<tensor::EmptyOp>(loc, tensorTy.getShape(), elemTy);
    };

    SmallVector<Value> terms;
    for (auto &kv : leafCounts) {
      if (kv.second == 1) {
        terms.push_back(kv.first);
        continue;
      }
      APInt cVal(width, static_cast<uint64_t>(kv.second), /*isSigned=*/false);
      Value cst = rewriter.create<arith::ConstantOp>(
          loc, DenseElementsAttr::get(tensorTy,
                                      rewriter.getIntegerAttr(elemTy, cVal)));
      terms.push_back(createLinalgBinary<linalg::BinaryFn::mul>(
          rewriter, loc, kv.first, cst, emptyInit()));
    }
    Value sum = terms.front();
    for (Value term : llvm::drop_begin(terms))
      sum = createLinalgBinary<linalg::BinaryFn::add>(rewriter, loc, sum, term,
                                                      emptyInit());
    rewriter.replaceOp(root, sum);
    for (linalg::ElemwiseBinaryOp e : removeOp)
      if (e->use_empty())
        rewriter.eraseOp(e);
    return success();
  }
};

/// Check if a value is a scalar constant (arith.constant with scalar type).
/// Looks through FillOp and CastOp chains.
static bool isScalarConstant(Value v) {
  auto type = getElementTypeOrSelf(v);
  if (isa<FloatType>(type)) {
    APFloat val(cast<FloatType>(type).getFloatSemantics());
    if (matchPattern(v, m_ConstantFloat(&val)))
      return true;
  } else if (type.isIntOrIndex()) {
    APInt val;
    if (matchPattern(v, m_ConstantInt(&val)))
      return true;
  }

  auto defineOp = v.getDefiningOp();
  if (!defineOp)
    return false;

  auto resIdx = cast<OpResult>(v).getResultNumber();
  if (auto fillOp = dyn_cast<linalg::FillOp>(defineOp))
    return isScalarConstant(fillOp.getOperand(resIdx));
  if (auto castOp = dyn_cast<hfusion::CastOp>(defineOp))
    return isScalarConstant(castOp.getOperand(resIdx));

  return false;
}

/// Extract scalar constant value from a Value by looking through fill ops.
static std::optional<Attribute> extractScalarConstAttr(Value v) {
  auto type = getElementTypeOrSelf(v);
  if (isa<FloatType>(type)) {
    APFloat val(cast<FloatType>(type).getFloatSemantics());
    if (matchPattern(v, m_ConstantFloat(&val)))
      return FloatAttr::get(type, val);
  } else if (type.isIntOrIndex()) {
    APInt val;
    if (matchPattern(v, m_ConstantInt(&val)))
      return IntegerAttr::get(type, val);
  }

  auto defineOp = v.getDefiningOp();
  if (!defineOp)
    return std::nullopt;

  auto resIdx = cast<OpResult>(v).getResultNumber();
  if (auto fillOp = dyn_cast<linalg::FillOp>(defineOp))
    return extractScalarConstAttr(fillOp.getOperand(resIdx));
  if (auto castOp = dyn_cast<hfusion::CastOp>(defineOp))
    return extractScalarConstAttr(castOp.getOperand(resIdx));

  return std::nullopt;
}

/// If \p elemOp is an elemwise_binary<mul>(matmul_result, constant) or
/// elemwise_binary<sub>(0, matmul_result), return the matmul result and the
/// scalar constant attribute. For sub(0, x), returns nullopt to signal negate.
/// Returns {nullptr, nullopt} on failure.
static std::pair<Value, std::optional<Attribute>>
getScaledOperand(linalg::ElemwiseBinaryOp elemOp) {
  if (elemOp.getFun() == linalg::BinaryFn::mul) {
    for (int i = 0; i < 2; ++i) {
      if (isScalarConstant(elemOp.getInputs()[i])) {
        auto constAttr = extractScalarConstAttr(elemOp.getInputs()[i]);
        if (constAttr.has_value())
          return {elemOp.getInputs()[1 - i], constAttr};
      }
    }
  } else if (elemOp.getFun() == linalg::BinaryFn::sub) {
    Value zeroOperand = elemOp.getInputs()[0];
    if (usesStrictZeroFold(elemOp)) {
      // Look-through casts may expose an integer attribute for a floating sub,
      // and linalg implicitly promotes an integer zero into a floating sub. The
      // negate sentinel below is exact only inside one modular integer domain.
      Type elementType = getElementTypeOrSelf(elemOp.getResult(0));
      if (!utils::hasIntegerDomain(elemOp, elementType))
        return {nullptr, std::nullopt};
      auto constAttr = extractScalarConstAttr(zeroOperand);
      if (constAttr.has_value()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(constAttr.value());
            intAttr && intAttr.getValue().isZero())
          return {elemOp.getInputs()[1], std::nullopt}; // sentinel: negate
      }
    } else if (isConstZero(zeroOperand)) {
      return {elemOp.getInputs()[1], std::nullopt}; // sentinel: negate
    }
  }
  return {nullptr, std::nullopt};
}

/// Hoist scalar multiplication through a matmul consumer to its output.
///
/// Converts:
///   %a = linalg.matmul ins(%x, %y) outs(%init1)
///   %scaled_a = linalg.elemwise_binary<mul>(%a, %k)  // or sub(0, %a)
///   %b = linalg.matmul ins(%scaled_a, %z) outs(%init2)
///
/// Into:
///   %a = linalg.matmul ins(%x, %y) outs(%init1)
///   %b = linalg.matmul ins(%a, %z) outs(%init2)
///   %scaled_b = linalg.elemwise_binary<mul>(%b, %k)  // or sub(0, %b)
///
/// This moves the vector operation to an epilogue position where it can
/// overlap with subsequent work, instead of blocking the matmul input path.
struct HoistScalarMulFromMatmulPattern
    : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp elemOp,
                                PatternRewriter &rewriter) const override {
    if (!elemOp.hasPureTensorSemantics() || elemOp->getNumResults() != 1)
      return failure();
    auto [producerMatmulResult, scalarConstAttr] = getScaledOperand(elemOp);
    if (!producerMatmulResult)
      return failure();

    // The scaled value must come from a matmul-like op
    auto *producerMatmulOp = producerMatmulResult.getDefiningOp();
    if (!producerMatmulOp || !hfusion::isMatmulOps(producerMatmulOp))
      return failure();

    // The scaling op must have a single use (a consumer matmul)
    if (!elemOp->hasOneUse())
      return failure();

    // Find the consumer matmul that uses the scaled result
    Operation *consumerOp = *elemOp->getUsers().begin();
    if (!hfusion::isMatmulOps(consumerOp))
      return failure();

    auto consumerMatmul = cast<linalg::LinalgOp>(consumerOp);
    if (!consumerMatmul.hasPureTensorSemantics() ||
        consumerOp->getNumResults() != 1)
      return failure();
    Value consumerResult = consumerOp->getResult(0);

    // Check which input of the consumer matmul uses the scaled value
    int inputIdx = -1;
    for (int i = 0; i < 2; ++i) {
      if (consumerMatmul.getDpsInputs()[i] == elemOp.getResult(0)) {
        inputIdx = i;
        break;
      }
    }
    if (inputIdx == -1)
      return failure();

    // Only hoist if the producer matmul has zero init/accumulator.
    // For the consumer, we need to check if it has a bias (non-zero init).
    // The transformation k*(A*B)*C + bias != A*B*C*k + bias, so we cannot
    // hoist through a consumer with bias.
    auto producerMatmul = cast<linalg::LinalgOp>(producerMatmulOp);
    Value producerInit = producerMatmul.getDpsInits()[0];
    Value consumerInit = consumerMatmul.getDpsInits()[0];
    if (!isConstZero(producerInit) || !isConstZero(consumerInit))
      return failure();

    // A negate sentinel (zero lhs, passed as nullopt) turns the scaled value
    // into mul(x, -1). On targets with strict zero folding that is exact only
    // inside one modular integer domain, not across an implicit promotion.
    if (!scalarConstAttr.has_value() && usesStrictZeroFold(elemOp)) {
      Type elementType = getElementTypeOrSelf(elemOp.getResult(0));
      if (!utils::hasIntegerDomain(producerMatmul, elementType) ||
          !utils::hasIntegerDomain(consumerMatmul, elementType))
        return failure();
    }

    Location loc = elemOp.getLoc();
    OpBuilder::InsertionGuard guard(rewriter);

    // Replace consumer's input with the unscaled producer result
    Value unscaledProducer = producerMatmulResult;
    rewriter.modifyOpInPlace(consumerOp, [&]() {
      consumerMatmul.getDpsInputOperand(inputIdx)->set(unscaledProducer);
    });

    // Create the scaled version of the consumer's result
    rewriter.setInsertionPointAfter(consumerOp);

    auto consumerResultType = cast<RankedTensorType>(consumerResult.getType());
    Type elemType = consumerResultType.getElementType();

    // Always create a fresh arith::ConstantOp with the scalar constant value
    Value scalarConstToUse;
    if (!scalarConstAttr.has_value()) {
      // For sub(0, x) case, create -1 constant
      if (!usesStrictZeroFold(elemOp) && isa<FloatType>(elemType)) {
        scalarConstToUse = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getFloatAttr(elemType, -1.0));
      } else {
        scalarConstToUse = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getIntegerAttr(elemType, -1));
      }
    } else {
      // Create new constant from the extracted attribute (cast to TypedAttr)
      scalarConstToUse = rewriter.create<arith::ConstantOp>(
          loc, cast<TypedAttr>(scalarConstAttr.value()));
    }

    Value emptyTensor = rewriter.create<tensor::EmptyOp>(
        loc, consumerResultType.getShape(), elemType);

    Value scaledConsumer = createLinalgBinary<linalg::BinaryFn::mul>(
        rewriter, loc, consumerResult, scalarConstToUse, emptyTensor);

    // Replace the consumer result with the scaled version, but exclude the use
    // we just created in scaledConsumer itself to avoid circular dependency
    rewriter.replaceAllUsesExcept(consumerResult, scaledConsumer,
                                  scaledConsumer.getDefiningOp());

    // The elemOp is now dead and will be cleaned up
    return success();
  }
};

static bool isMmadOrMatmul(Operation *op) {
  return isa<linalg::MatmulOp, linalg::BatchMatmulOp, hfusion::MatMulMxOp>(op);
}

// Follow a reshape so an expand or collapse between the transpose result and
// the cube op still counts as a use.
static bool resultUsedByMmadOrMatmul(Value result) {
  SmallVector<Value, 4> worklist{result};
  SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    for (Operation *user : current.getUsers()) {
      if (isMmadOrMatmul(user))
        return true;
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(
              user) &&
          user->getNumResults() == 1)
        worklist.push_back(user->getResult(0));
    }
  }
  return false;
}

// Dot lowers to matmul. The value being transposed is that result, often
// after a cast or a slice, so it is not a user of the transpose. Walk those
// producers. A packed copy of a cube result drops the L0C transpose that
// fixpipe would have emitted and stores the untransposed tile.
static bool producedByMmadOrMatmul(Value value) {
  SmallVector<Value, 4> worklist{value};
  SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    Operation *def = current.getDefiningOp();
    if (!def)
      continue;
    if (isMmadOrMatmul(def))
      return true;
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(def)) {
      worklist.push_back(reshape.getSource());
      continue;
    }
    if (auto cast = dyn_cast<CastOp>(def)) {
      worklist.push_back(cast.getInputs().front());
      continue;
    }
    if (auto unary = dyn_cast<linalg::ElemwiseUnaryOp>(def)) {
      if (!unary.getInputs().empty())
        worklist.push_back(unary.getInputs().front());
      continue;
    }
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp,
            tensor::ExtractSliceOp>(def))
      worklist.push_back(def->getOperand(0));
  }
  return false;
}

// Only these two tensor transposes, and only when the op stands alone:
//   tensor<1xAxT> -> tensor<Ax1xT>
//   tensor<Ax1xT> -> tensor<1xAxT>
// with A > 1, permutation [1, 0], outs defined by tensor.empty, the input
// used only by this transpose, the result not feeding a matmul or mmad, and
// the input not produced by a matmul or mmad (including through cast, unary,
// slice, or reshape).
// linalg.copy needs equal shapes, so the rewrite is
// collapse -> copy into a flat tensor.empty -> expand.
struct CopyUnitAxisTranspose : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp transOp,
                                PatternRewriter &rewriter) const final {
    if (!transOp.hasPureTensorSemantics() || transOp->getNumResults() != 1)
      return failure();
    if (isOpTriviallyDead(transOp))
      return failure();
    Value input = transOp.getInput();
    if (!input.hasOneUse())
      return failure();
    if (!transOp.getInit().getDefiningOp<tensor::EmptyOp>())
      return failure();
    Value result = transOp.getResult()[0];
    if (resultUsedByMmadOrMatmul(result) || producedByMmadOrMatmul(input))
      return failure();
    if (input.getDefiningOp<linalg::TransposeOp>() ||
        llvm::any_of(result.getUsers(), [](Operation *user) {
          return isa<linalg::TransposeOp>(user);
        }))
      return failure();

    ArrayRef<int64_t> perm = transOp.getPermutation();
    if (perm.size() != 2 || perm[0] != 1 || perm[1] != 0)
      return failure();

    auto srcTy = dyn_cast<RankedTensorType>(input.getType());
    auto resTy = dyn_cast<RankedTensorType>(result.getType());
    if (!srcTy || !resTy || !srcTy.hasStaticShape() || !resTy.hasStaticShape())
      return failure();
    if (srcTy.getRank() != 2 || resTy.getRank() != 2)
      return failure();
    if (srcTy.getElementType() != resTy.getElementType())
      return failure();

    int64_t d0 = srcTy.getDimSize(0);
    int64_t d1 = srcTy.getDimSize(1);
    bool rowToColumn = d0 == 1 && d1 > 1;
    bool columnToRow = d0 > 1 && d1 == 1;
    if (!rowToColumn && !columnToRow)
      return failure();
    if (resTy.getDimSize(0) != d1 || resTy.getDimSize(1) != d0)
      return failure();

    Location loc = transOp.getLoc();
    auto flatTy = RankedTensorType::get({d0 * d1}, srcTy.getElementType());
    SmallVector<ReassociationIndices, 1> reassoc = {{0, 1}};
    Value collapsed =
        rewriter.create<tensor::CollapseShapeOp>(loc, flatTy, input, reassoc);
    Value empty = rewriter.create<tensor::EmptyOp>(loc, flatTy.getShape(),
                                                   flatTy.getElementType());
    auto copied = rewriter.create<linalg::CopyOp>(loc, collapsed, empty);
    SmallVector<OpFoldResult, 2> outShape = {
        rewriter.getIndexAttr(resTy.getDimSize(0)),
        rewriter.getIndexAttr(resTy.getDimSize(1))};
    Value expanded = rewriter.create<tensor::ExpandShapeOp>(
        loc, resTy, copied.getResult(0), reassoc, outShape);
    rewriter.replaceOp(transOp, expanded);
    return success();
  }
};

void populateSimplifyOpsPattern(RewritePatternSet &patterns) {
  patterns.add<HoistScalarMulFromMatmulPattern>(patterns.getContext());
  patterns.add<CollapseElemwiseAddTreeToMul>(patterns.getContext());
  patterns.add<MergeConsecutiveCopiesPattern>(patterns.getContext());
  patterns.add<LoopedCastOpPattern>(patterns.getContext());
  patterns.add<CastOpPattern>(patterns.getContext());
  patterns.add<TransposeOpPattern>(patterns.getContext());
  patterns.add<CopyUnitAxisTranspose>(patterns.getContext());
  patterns.add<ElemBinaryPattern<hfusion::ElemwiseBinaryOp>>(
      patterns.getContext());
  patterns.add<ElemBinaryPattern<linalg::ElemwiseBinaryOp>>(
      patterns.getContext());
}

void SimplifyOpsPass::runOnOperation() {
  RewritePatternSet patterns(&getContext());
  // MergeConsecutiveCopiesPattern produces hfusion::DeinterleaveOp which is an
  // Ascend950-specific hardware operation. Only enable it on Ascend950 targets.
  if (auto moduleOp = getOperation()->getParentOfType<ModuleOp>()) {
    if (hacc::utils::isAscend950(moduleOp)) {
      patterns.add<MergeConsecutiveCopiesPattern>(patterns.getContext());
    }
  }
  populateSimplifyOpsPattern(patterns);
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
    return signalPassFailure();
  }
}

} // anonymous namespace

std::unique_ptr<Pass> mlir::hfusion::createSimplifyOpsPass() {
  return std::make_unique<SimplifyOpsPass>();
}
