//===--------------------- OutlineVectorFunction.cpp ----------------------===//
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

#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/SCF/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Transform/IR/TransformOps.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/Transform/Transforms/TransformInterpreterUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir {
#define GEN_PASS_DEF_OUTLINEVECTORFUNCTION
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "outline-vector-function"

using namespace mlir;
using namespace mlir::hfusion;

namespace {
struct OutlineVectorFunctionPass
    : public impl::OutlineVectorFunctionBase<OutlineVectorFunctionPass> {
public:
  void runOnOperation() override;
};

static Value getOpTransformHandle(std::string label, OpBuilder &builder,
                                  transform::SequenceOp seqOp) {
  DictionaryAttr opAttr = builder.getDictionaryAttr(
      builder.getNamedAttr(label, builder.getUnitAttr()));
  Value opHandle =
      builder
          .create<transform::MatchOp>(
              seqOp.getLoc(), builder.getType<transform::AnyOpType>(),
              seqOp.getBodyBlock()->getArguments().front(), ArrayAttr(),
              transform::MatchInterfaceEnumAttr{}, opAttr, DictionaryAttr{},
              TypeAttr{}, ArrayAttr{})
          .getResults();
  return opHandle;
}

static bool loopHasOutlinedLoopAttr(Operation *op) {
  for (NamedAttribute attr : op->getAttrs()) {
    if (attr.getName().strref().starts_with("outlined-loop-target-")) {
      return true;
    }
  }
  return false;
}

// A scope.scope wrapped around one AutoVectorizeV2 fused node. Uses a distinct
// prefix from `loopHasOutlinedLoopAttr` so the fused loop inside the scope is
// never mistaken for the scope.
static bool scopeHasOutlineAttr(Operation *op) {
  for (NamedAttribute attr : op->getAttrs()) {
    if (attr.getName().strref().starts_with("outlined-scope-target-")) {
      return true;
    }
  }
  return false;
}

// Unpack the temporary scope.scope that AutoVectorizeV2 wraps each fused node
// in. This stage still outlines at loop granularity, so once the scope has
// served its purpose (keeping every op the node lowers to, including a full
// reduction's combining ops) it is hoisted back into the parent block; the
// fused loops it contained then outline exactly as they did before the scope
// existed.
// TODO: Replace this code with scope-based outlining (see #651, 1.2-1.3).
static void eliminateOutlineScopes(func::FuncOp func) {
  SmallVector<scope::ScopeOp> scopes;
  func.walk([&](scope::ScopeOp scope) {
    if (scopeHasOutlineAttr(scope))
      scopes.push_back(scope);
  });
  for (scope::ScopeOp scope : scopes) {
    Block &body = scope.getRegion().front();
    auto ret = cast<scope::ReturnOp>(body.getTerminator());
    SmallVector<Value> results(ret.getOperands());
    SmallVector<Operation *> ops;
    for (Operation &op : body.without_terminator())
      ops.push_back(&op);
    for (Operation *op : ops)
      op->moveBefore(scope);
    scope->replaceAllUsesWith(results);
    scope->erase();
  }
}

/// `isFill` marks a vector function outlined around a fill, so that a later
/// pass can look for a constant to forward to its readers without having to
/// hunt for fills by inspecting every function body. Whether the fill really
/// does stamp a compile-time constant is for that pass to establish.
static void outlineLoopsIntoVF(SmallVector<Value> &loopHandles, Location loc,
                               OpBuilder &builder, std::string vfName,
                               bool isFill = false) {
  if (loopHandles.size() == 0)
    return;
  auto outlineOp = builder.create<transform::ExtendedLoopOutlineOp>(
      loc,
      SmallVector<Type>{builder.getType<transform::AnyOpType>(),
                        builder.getType<transform::AnyOpType>()},
      loopHandles, vfName);
  builder.create<transform::AnnotateOp>(loc, outlineOp.getFunction(),
                                        mlir::hivm::VectorFunctionAttr::name,
                                        nullptr);
  builder.create<transform::AnnotateOp>(loc, outlineOp.getFunction(),
                                        "no_inline", nullptr);
  if (isFill)
    builder.create<transform::AnnotateOp>(loc, outlineOp.getFunction(),
                                          kFillVFAttrName, nullptr);
  builder.create<transform::AnnotateOp>(
      loc, outlineOp.getCall(), mlir::hivm::VectorFunctionAttr::name, nullptr);
  builder.create<transform::AnnotateOp>(loc, outlineOp.getCall(), "no_inline",
                                        nullptr);
  loopHandles.clear();
}

static void removeLabelsForOutlinedLoops(Operation *op) {
  for (NamedAttribute attr : op->getAttrs()) {
    if (attr.getName().strref().contains("outlined")) {
      op->removeAttr(attr.getName().strref());
    }
  }
}

static void duplicateReusedValuesForInnerSCFForOp(scf::ForOp loop,
                                                  OpBuilder &builder) {
  OpBuilder::InsertionGuard g(builder);
  DominanceInfo domInfo;
  auto loc = loop.getLoc();
  DenseSet<Value> set;
  loop.getBody()->walk([&](scf::ForOp innerLoop) {
    for (OpOperand &iterArg : innerLoop.getInitArgsMutable()) {
      Value src = iterArg.get();
      if (!src.getDefiningOp())
        continue;
      auto srcExtractOp = dyn_cast<tensor::ExtractSliceOp>(src.getDefiningOp());
      if (srcExtractOp)
        src = srcExtractOp.getSource();
      if (!src.getDefiningOp() || !domInfo.properlyDominates(src, loop))
        continue;
      if (!set.contains(src)) {
        auto ty = dyn_cast<RankedTensorType>(src.getType());
        if (!ty || !ty.hasStaticShape())
          continue;
        set.insert(src);
      } else {
        builder.setInsertionPoint(loop);
        auto ty = dyn_cast<RankedTensorType>(src.getType());
        Value duplicated = builder.create<tensor::EmptyOp>(loc, ty.getShape(),
                                                           ty.getElementType());
        if (!isEmptyLikeTensor(src)) {
          duplicated =
              builder.create<linalg::CopyOp>(loc, src, duplicated).getResult(0);
        }
        if (srcExtractOp) {
          builder.setInsertionPoint(srcExtractOp);
          auto newSrcExtractOp = builder.create<tensor::ExtractSliceOp>(
              loc, srcExtractOp.getType(), duplicated,
              srcExtractOp.getMixedOffsets(), srcExtractOp.getMixedSizes(),
              srcExtractOp.getMixedStrides());
          iterArg.assign(newSrcExtractOp.getResult());
        } else {
          iterArg.assign(duplicated);
        }
      }
    }
  });
}

/// The ccec VF launch parameter block packs the trip count of each outlined
/// vector loop into a 16-bit field (INT_HIVM_INSERT_REG ..., 0, 15). Split such
/// loops into consecutive chunks of at most kMaxVFLoopTrip iterations; each
/// chunk stays in the same VF, with a representable hardware loop count.
static constexpr int64_t kMaxVFLoopTrip = 65535;

/// Record the unique direct call to each VF. A null entry means multiple
/// call sites; missing entries have no direct calls. Neither is handled here.
static DenseMap<Operation *, func::CallOp> collectVFCalls(ModuleOp module) {
  DenseMap<Operation *, func::CallOp> calls;
  SymbolTableCollection symbols;
  module.walk([&](func::CallOp call) {
    auto func = symbols.lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (!func || func.isDeclaration() || !hivm::isVF(func))
      return;
    auto [it, inserted] = calls.try_emplace(func, call);
    if (!inserted)
      it->second = nullptr;
  });
  return calls;
}

static LogicalResult splitLargeTripOutlinedLoops(func::FuncOp func,
                                                 func::CallOp call) {
  DenseMap<Value, int64_t> constants;
  for (auto [arg, operand] : llvm::zip(func.getArguments(), call.getOperands()))
    if (auto constant = getConstantIntValue(operand))
      constants[arg] = *constant;
  auto resolve = [&](Value value) -> std::optional<int64_t> {
    if (auto constant = getConstantIntValue(value))
      return constant;
    auto it = constants.find(value);
    if (it != constants.end())
      return it->second;
    return std::nullopt;
  };
  // Post-order processes inner loops before cloning their parent. No nested
  // operation pointers survive a parent rewrite and no fixpoint scan is needed.
  SmallVector<scf::ForOp> loops;
  func.walk<WalkOrder::PostOrder>(
      [&](scf::ForOp loop) { loops.push_back(loop); });
  OpBuilder builder(func.getContext());
  for (scf::ForOp loop : loops) {
    auto lb = resolve(loop.getLowerBound());
    auto ub = resolve(loop.getUpperBound());
    auto step = resolve(loop.getStep());
    if (!lb || !ub || !step) {
      loop.emitRemark("dynamic VF loop count was not checked against the ")
          << "16-bit launch limit; runtime chunking may be required";
      continue;
    }
    if (loop->hasAttr("unsignedCmp")) {
      loop.emitRemark("unsigned VF loop count legalization is unsupported");
      continue;
    }
    if (*step <= 0) {
      loop.emitRemark("non-positive VF loop step; ")
          << "16-bit launch count was not checked";
      continue;
    }
    if (failed(scf::utils::splitForOpByTripCount(builder, loop, *lb, *ub, *step,
                                                 kMaxVFLoopTrip))) {
      loop.emitError("failed to split the VF loop by trip count to satisfy ")
          << "the 16-bit launch limit";
      return failure();
    }
  }
  return success();
}

void OutlineVectorFunctionPass::runOnOperation() {
  ModuleOp module = getOperation();
  OpBuilder builder(module.getContext());
  // Outlining still works at loop granularity, so unpack the scopes first and
  // let the existing loop path below see the fused loops in their original
  // block.
  // TODO: Replace this code with scope-based outlining (see #651, 1.2-1.3).
  module.walk([&](func::FuncOp func) { eliminateOutlineScopes(func); });
  module.walk([&](func::FuncOp func) {
    func.walk([&](scf::ForOp forOp) {
      if (!loopHasOutlinedLoopAttr(forOp))
        return;
      duplicateReusedValuesForInnerSCFForOp(forOp, builder);
    });
    std::string vfNamePrefix = func.getSymName().str() + "_outlined_vf_";
    int vfIdx = -1;
    builder.setInsertionPointAfter(func);
    transform::SequenceOp seqOp = builder.create<transform::SequenceOp>(
        func.getLoc(), TypeRange(),
        transform::FailurePropagationMode::Propagate,
        builder.getType<transform::AnyOpType>(),
        [](OpBuilder &b, Location nested, Value rootH) {
          b.create<transform::YieldOp>(nested, ValueRange());
        });
    auto loc = seqOp.getLoc();
    builder.setInsertionPointToStart(seqOp.getBodyBlock());
    func.walk([&](Block *block) {
      int loopIdxInVf = -1;
      Operation *prevLoop = nullptr;
      SmallVector<Value> loopHandles;
      for (Operation &operation : block->getOperations()) {
        Operation *op = &operation;
        if (op->hasAttr("outlinedLoopWithFill")) {
          assert(isa<scf::ForOp>(op));
          outlineLoopsIntoVF(loopHandles, loc, builder,
                             vfNamePrefix + std::to_string(vfIdx));
          vfIdx++;
          std::string loopLabel = vfNamePrefix + std::to_string(vfIdx);
          op->setAttr(loopLabel, builder.getUnitAttr());
          loopHandles.push_back(
              getOpTransformHandle(loopLabel, builder, seqOp));
          outlineLoopsIntoVF(loopHandles, loc, builder,
                             vfNamePrefix + std::to_string(vfIdx),
                             /*isFill=*/true);
          prevLoop = nullptr;
        } else if (loopHasOutlinedLoopAttr(op)) {
          assert(isa<scf::ForOp>(op));
          if (!prevLoop || op->getPrevNode() != prevLoop) {
            vfIdx++;
            loopIdxInVf = -1;
          }
          loopIdxInVf++;
          std::string loopLabel = vfNamePrefix + std::to_string(vfIdx) + "_" +
                                  std::to_string(loopIdxInVf);
          op->setAttr(loopLabel, builder.getUnitAttr());
          loopHandles.push_back(
              getOpTransformHandle(loopLabel, builder, seqOp));
          prevLoop = op;
        } else {
          outlineLoopsIntoVF(loopHandles, loc, builder,
                             vfNamePrefix + std::to_string(vfIdx));
          prevLoop = nullptr;
        }
      }
    });
    transform::TransformOptions options;
    options.enableExpensiveChecks(false);
    LogicalResult result = transform::applyTransformNamedSequence(
        func, seqOp, func->getParentOfType<ModuleOp>(), options);
    seqOp->erase();
    if (failed(result))
      func->emitError(
          "Failed to outline vector function from loops of current function.");
  });

  // Preserve the existing VF boundaries first, then legalize loop counts
  // inside those functions. No chunk labels or regrouping are needed.
  const auto calls = collectVFCalls(module);
  module.walk([&](func::FuncOp func) {
    if (!hivm::isVF(func))
      return;
    auto it = calls.find(func);
    if (it == calls.end() || !it->second) {
      func.emitRemark("VF does not have exactly one direct call site; ")
          << "16-bit loop trip limit was not checked";
      return;
    }
    if (failed(splitLargeTripOutlinedLoops(func, it->second)))
      signalPassFailure();
  });

  module.walk([&](scf::ForOp forOp) { removeLabelsForOutlinedLoops(forOp); });
}

} // anonymous namespace

std::unique_ptr<Pass> mlir::hfusion::createOutlineVectorFunctionPass() {
  return std::make_unique<OutlineVectorFunctionPass>();
}
