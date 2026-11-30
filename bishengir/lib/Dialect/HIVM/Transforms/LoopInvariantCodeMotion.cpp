//===- LoopInvariantCodeMotion.cpp - LICM with an inplace-safe admission ---===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
//
// Upstream `loop-invariant-code-motion`, restricted.
//
// Admission is upstream's rule verbatim -- `isMemoryEffectFree(op)` and
// `isSpeculatable(op)` -- with one extra rejection: an operation whose result
// is consumed inside the loop as an `inplace_outs` operand is not invariant.
// The consumer writes that result's storage, so hoisting the producer leaves a
// single buffer serving every iteration and iteration N+1 overwrites the result
// iteration N still owns. The symptom is a wrong numeric result with no
// diagnostic: both the write and the read look correct in isolation.
//
// Why the effect model alone does not cover this: upstream's decision inspects
// only the candidate operation, never its users. `getEffectsForCustomOps`
// reports a Write on the CustomOp's inplace operand, which makes the CustomOp
// itself non-hoistable (upstream rejects it via `isMemoryEffectFree`), but says
// nothing about whatever produced the value that operand refers to. So the
// producer still hoists unless the restriction below blocks it.
//
// Structure: `moveLoopInvariantCode` is upstream's own extension point. Its
// documentation says "Users must supply three callbacks", and `triton-licm`
// extends the same utility. Calling it once with a composed predicate keeps a
// single traversal, so every upstream change to the walk -- worklist order,
// re-examining users after a hoist, nested-region handling -- is inherited
// rather than re-implemented here. Only the admission rule is duplicated, which
// is unavoidable: extending it is the entire purpose of this pass.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

namespace mlir {
namespace hivm {
#define GEN_PASS_DEF_HIVMLOOPINVARIANTCODEMOTION
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace hivm
} // namespace mlir

using namespace mlir;

namespace mlir {
namespace hivm {
namespace {

/// Upstream's admission rule. Kept as its own function so the composition below
/// reads as "upstream, minus one case" rather than a re-implementation.
static bool isUpstreamHoistable(Operation *op) {
  return isMemoryEffectFree(op) && isSpeculatable(op);
}

/// True when some input of `op` is bound in place to an output by
/// `inplace_outs`, i.e. the op writes the storage behind that input operand.
static bool writesInputInPlace(Operation *op) {
  auto custom = dyn_cast<CustomOp>(op);
  if (!custom)
    return false;
  for (unsigned output = 0; output < custom.getOutputs().size(); ++output)
    if (custom.getInplaceInputIndexForOutput(output))
      return true;
  return false;
}

/// True when `value` is used inside `region` as an operand that an
/// `inplace_outs` CustomOp writes. Hoisting `value`'s producer would make every
/// iteration reuse the same buffer and lose the previous iteration's result.
///
/// View-like ops are followed, because they address the same storage under a
/// different type: a kernel typically reaches its inplace operand through a
/// `tensor.collapse_shape` or `memref.cast`, never straight from the producer.
/// Stopping at the producer's direct users misses exactly the case this pass
/// exists for.
static bool isWrittenInPlaceInside(Value value, Region *region,
                                   unsigned depth = 0) {
  // Alias chains are short in practice; the bound only guards against
  // pathological IR that would otherwise recurse without limit.
  constexpr unsigned kMaxAliasDepth = 8;
  if (depth > kMaxAliasDepth)
    return false;

  for (Operation *user : value.getUsers()) {
    if (!region->isAncestor(user->getParentRegion()))
      continue;

    if (writesInputInPlace(user)) {
      for (OpOperand &operand : user->getOpOperands())
        if (operand.get() == value)
          return true;
      continue;
    }

    // Follow ops that forward the same storage under another type. A kernel
    // reaches its inplace operand through such an op, never straight from the
    // producer, so stopping at the producer's direct users misses the case this
    // pass exists for.
    //
    // `ViewLikeOpInterface` covers memref views (subview, cast, reinterpret) but
    // notably not the tensor reshapes: `tensor.collapse_shape` and
    // `tensor.expand_shape` are declared `Pure` and implement no view
    // interface, so they are listed explicitly. `bufferization.to_tensor` is
    // what an un-bufferized kernel uses to spell the same forwarding.
    if (!isa<ViewLikeOpInterface, CastOpInterface, tensor::CollapseShapeOp,
             tensor::ExpandShapeOp, bufferization::ToTensorOp>(user))
      continue;
    for (Value result : user->getResults())
      if (isWrittenInPlaceInside(result, region, depth + 1))
        return true;
  }
  return false;
}

/// The one restriction this pass adds to upstream: an op whose result is
/// consumed in place inside the loop is not loop-invariant, because the
/// consumer mutates that result's storage on every iteration.
static bool isPinnedByInplaceUse(Operation *op, Region *region) {
  for (Value result : op->getResults())
    if (isWrittenInPlaceInside(result, region))
      return true;
  return false;
}

struct LoopInvariantCodeMotion
    : public impl::HIVMLoopInvariantCodeMotionBase<LoopInvariantCodeMotion> {
  void runOnOperation() override;
};
} // namespace

void LoopInvariantCodeMotion::runOnOperation() {
  // One traversal, upstream's, with a composed admission rule. The loop walk
  // visits innermost-first and re-examines an op's users after a hoist, both
  // inherited from `moveLoopInvariantCode`.
  getOperation()->walk([&](LoopLikeOpInterface loopLike) {
    moveLoopInvariantCode(
        loopLike.getLoopRegions(),
        // isDefinedOutsideRegion -- upstream's.
        [&](Value value, Region *) {
          return loopLike.isDefinedOutsideOfLoop(value);
        },
        // shouldMoveOutOfRegion -- upstream's rule, minus the inplace case.
        [](Operation *op, Region *region) {
          return isUpstreamHoistable(op) && !isPinnedByInplaceUse(op, region);
        },
        // moveOutOfRegion -- upstream's.
        [&](Operation *op, Region *) { loopLike.moveOutOfLoop(op); });
  });
}
} // namespace hivm
} // namespace mlir

std::unique_ptr<Pass> mlir::hivm::createLoopInvariantCodeMotionPass() {
  return std::make_unique<hivm::LoopInvariantCodeMotion>();
}
