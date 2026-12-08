//===- ConstantizeBufferSize.cpp --------------------------------*- C++ -*-===//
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
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/Support/CheckedArithmetic.h"

namespace mlir {
#define GEN_PASS_DEF_CONSTANTIZEBUFFERSIZE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
/// Query the constant upper bound of a dynamic size. Unlike the community
/// helper, a bound that does not fit into int64_t is not converted (the
/// conversion asserts or truncates); `tooLarge` reports it instead.
class CheckedUpperBound : public ValueBoundsConstraintSet {
public:
  explicit CheckedUpperBound(MLIRContext *ctx)
      : ValueBoundsConstraintSet(ctx, [](Value, std::optional<int64_t>,
                                        ValueBoundsConstraintSet &) {
          return false;
        }) {}

  FailureOr<int64_t> compute(Value value, bool &tooLarge) {
    int64_t pos = insert(Variable(value), /*isSymbol=*/false);
    assert(pos == 0 && "expected first column");
    processWorklist();
    std::optional<llvm::DynamicAPInt> bound =
        cstr.getConstantBound(presburger::BoundType::UB, pos);
    if (!bound)
      return failure();
    if (*bound < llvm::DynamicAPInt(INT64_MIN) ||
        *bound > llvm::DynamicAPInt(INT64_MAX)) {
      tooLarge = true;
      return failure();
    }
    return static_cast<int64_t>(*bound);
  }
};

/// Return the exact size of a buffer with `shape` and `elemType` in bits, or
/// std::nullopt if it does not fit into int64_t.
///
/// The int64 helper (utils::getStaticTotalSizeInBits) silently wraps for large
/// shapes, which would materialize a zero or too small buffer.
static std::optional<int64_t> getBufferSizeInBits(ArrayRef<int64_t> shape,
                                                  Type elemType) {
  int64_t totalBits = 1;
  for (int64_t size : shape) {
    std::optional<int64_t> product = llvm::checkedMul(totalBits, size);
    if (!product)
      return std::nullopt;
    totalBits = *product;
  }
  return llvm::checkedMul(
      totalBits, static_cast<int64_t>(elemType.getIntOrFloatBitWidth()));
}

struct ConstantizeBufferPass
    : public impl::ConstantizeBufferSizeBase<ConstantizeBufferPass> {
  using Base = impl::ConstantizeBufferSizeBase<ConstantizeBufferPass>;
  using Base::Base;
  void runOnOperation() override;
};

template <typename AllocLikeOp>
struct ConstantizeAllocLikeOp : public OpRewritePattern<AllocLikeOp> {
public:
  ConstantizeAllocLikeOp(MLIRContext *ctx, bool *sawSizeError)
      : OpRewritePattern<AllocLikeOp>(ctx),
        sawSizeError(sawSizeError) {}

  LogicalResult matchAndRewrite(AllocLikeOp op,
                                PatternRewriter &rewriter) const override {
    auto dynSizes = op.getDynamicSizes();
    // No change if alloc is already fully static.
    if (dynSizes.empty())
      return failure();

    // memref.view can only produce identity-layout memrefs. Rewriting an alloc
    // with a non-identity layout would create invalid IR (the view verifier
    // rejects it), so conservatively keep such allocs as they are.
    if (!op.getType().getLayout().isIdentity())
      return rewriter.notifyMatchFailure(
          op, " alloc with non-identity layout cannot be constantized");

    SmallVector<Value> newDynSizes;
    SmallVector<int64_t> newStaticSizes;
    MemRefType currentMemRefType = op.getType();
    auto currentSizes = currentMemRefType.getShape();
    int dynSizeIdx = 0;
    for (auto size : currentSizes) {
      if (!ShapedType::isDynamic(size)) {
        newStaticSizes.push_back(size);
        continue;
      }
      auto dynSize = dynSizes[dynSizeIdx];
      dynSizeIdx++;
      CheckedUpperBound query(op.getContext());
      bool tooLarge = false;
      FailureOr<int64_t> upperBound = query.compute(dynSize, tooLarge);
      if (tooLarge) {
        op.emitError() << "cannot constantize the buffer size: the dynamic size "
                          "has a constant upper bound that does not fit into "
                          "int64_t";
        if (sawSizeError)
          *sawSizeError = true;
        return failure();
      }
      // If failed to compute constant upper bound, do nothing.
      if (failed(upperBound)) {
        newStaticSizes.push_back(size);
        newDynSizes.push_back(dynSize);
        continue;
      }
      newStaticSizes.push_back(*upperBound);
    }
    if (newStaticSizes == currentSizes)
      return rewriter.notifyMatchFailure(op, " already constantized");

    // Compute the required size in APInt: the int64 helper
    // (utils::getStaticTotalSizeInBits) silently wraps for large shapes, which
    // would materialize a zero or too small buffer.
    if (llvm::any_of(newStaticSizes, [](int64_t size) {
          return ShapedType::isDynamic(size);
        }))
      return rewriter.notifyMatchFailure(
          op, " all dynamic dimensions should be constantized");

    std::optional<int64_t> totalBits = getBufferSizeInBits(
        newStaticSizes, currentMemRefType.getElementType());
    if (!totalBits) {
      op.emitError() << "cannot constantize the buffer size: the buffer size "
                        "does not fit into int64_t";
      if (sawSizeError)
        *sawSizeError = true;
      return failure();
    }

    int64_t totalBytes = static_cast<int64_t>(
        llvm::divideCeil(*totalBits, utils::kBitsToByte));
    auto bufferSizeInBytes = getAnnotatedBufferSizeInBytes(op.getResult());
    if (bufferSizeInBytes.has_value()) {
      if (totalBytes > bufferSizeInBytes.value())
        return rewriter.notifyMatchFailure(
            op, " constantized buffer size should not exceed set buffer size");

      // Remove all buffer_size_in_byte annotations if alloc can be
      // constantized.
      eraseAnnotateBufferSizeUsers(op.getResult(), rewriter);
    }

    auto newType =
        MemRefType::get({totalBytes}, rewriter.getI8Type(), mlir::AffineMap{},
                        currentMemRefType.getMemorySpace());
    Location loc = op->getLoc();
    auto newAlloc =
        rewriter.create<AllocLikeOp>(loc, newType, op.getAlignmentAttr());
    newAlloc->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    auto startOffset = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    rewriter.replaceOpWithNewOp<memref::ViewOp>(
        op, /*resultType=*/currentMemRefType, /*source=*/newAlloc.getResult(),
        /*byte_shift=*/startOffset,
        /*sizes=*/op.getDynamicSizes());
    return success();
  }

private:
  /// Set when a constant bound exists but does not fit into int64_t; the pass
  /// reports an error and fails instead of silently keeping the alloc dynamic.
  bool *sawSizeError = nullptr;
  std::optional<int64_t> getAnnotatedBufferSizeInBytes(Value value) const {
    std::optional<Operation *> markMaybe =
        utils::getAnnotateOpWithAttr(value, utils::kBufferSizeInByteAttr);
    if (!markMaybe.has_value())
      return std::nullopt;

    auto markOp = cast<annotation::MarkOp>(markMaybe.value());
    return markOp->getAttrOfType<IntegerAttr>(utils::kBufferSizeInByteAttr)
        .getInt();
  }

  void eraseAnnotateBufferSizeUsers(Value value,
                                    PatternRewriter &rewriter) const {
    SmallVector<Operation *> annotateUsers;
    llvm::for_each(value.getUsers(), [&](Operation *user) {
      if (utils::isAnnotationWithAttr(user, utils::kBufferSizeInByteAttr))
        annotateUsers.push_back(user);
    });

    for (Operation *user : annotateUsers)
      hivm::removeMarkOpAttr(cast<annotation::MarkOp>(user),
                             utils::kBufferSizeInByteAttr, rewriter);
  }
};

} // namespace

void ConstantizeBufferPass::runOnOperation() {
  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp))
    return;

  RewritePatternSet patterns(&getContext());
  bool sawSizeError = false;
  patterns.add<ConstantizeAllocLikeOp<memref::AllocOp>,
               ConstantizeAllocLikeOp<memref::AllocaOp>>(patterns.getContext(),
                                                         &sawSizeError);
  (void)applyPatternsGreedily(funcOp, std::move(patterns));
  if (sawSizeError)
    signalPassFailure();
}

std::unique_ptr<Pass> mlir::hivm::createConstantizeBufferSizePass(
    const ConstantizeBufferSizeOptions &options) {
  return std::make_unique<ConstantizeBufferPass>(options);
}
