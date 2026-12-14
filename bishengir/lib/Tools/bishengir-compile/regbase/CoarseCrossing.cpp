//===- CoarseCrossing.cpp - Guard coarse CDF selection ------------------===//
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

#include "SamplerSelection.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;
namespace {

template <typename Combine, typename Collective>
bool combinesArguments(Collective op) {
  if (!op || op.getNumOperands() != 1 || op.getAxis() != 0)
    return false;
  Block &block = op.getCombineOp().front();
  if (block.getNumArguments() != 2 || !llvm::hasNItems(block, 2))
    return false;
  auto combine = dyn_cast<Combine>(block.front());
  return combine && combine.getLhs() == block.getArgument(0) &&
         combine.getRhs() == block.getArgument(1) &&
         block.getTerminator()->getOperand(0) == combine.getResult();
}

bool constantInt(Value value, int64_t &result) {
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto scalar = dyn_cast<IntegerAttr>(constant.getValue())) {
    result = scalar.getInt();
    return true;
  }
  auto tensor = dyn_cast<DenseIntElementsAttr>(constant.getValue());
  if (!tensor || !tensor.isSplat())
    return false;
  result = tensor.getSplatValue<APInt>().getSExtValue();
  return true;
}

bool isAllTrue(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  auto elements =
      constant ? dyn_cast<DenseIntElementsAttr>(constant.getValue()) : nullptr;
  return elements && elements.isSplat() &&
         elements.getSplatValue<APInt>().isOne();
}

// When the local threshold is used only in a later fallback, its computation
// can move there. Check the entire chain before moving any definitions.
struct DeferredTarget {
  arith::SubFOp subtract;
  arith::MaxNumFOp clamp;
  triton::SplatOp splat;
  Block *consumer = nullptr;

  bool match(triton::ReduceOp prefix, triton::ReduceOp total,
             arith::MulFOp threshold, triton::SplatOp coarseSplat) {
    if (!total->hasOneUse() || !coarseSplat->hasOneUse() ||
        !prefix->hasOneUse() || !llvm::hasNItems(threshold->getUses(), 2))
      return false;
    subtract = dyn_cast<arith::SubFOp>(*prefix->getUsers().begin());
    if (!subtract || subtract.getLhs() != threshold ||
        subtract.getRhs() != prefix->getResult(0) || !subtract->hasOneUse())
      return false;
    clamp = dyn_cast<arith::MaxNumFOp>(*subtract->getUsers().begin());
    if (!clamp || !clamp->hasOneUse())
      return false;
    splat = dyn_cast<triton::SplatOp>(*clamp->getUsers().begin());
    if (!splat || splat->use_empty())
      return false;
    Block *outer = prefix->getBlock();
    for (Operation *op : {total.getOperation(), threshold.getOperation(),
                          coarseSplat.getOperation(), subtract.getOperation(),
                          clamp.getOperation(), splat.getOperation()})
      if (op->getBlock() != outer)
        return false;
    Block *block = (*splat->getUsers().begin())->getBlock();
    auto tokenBranch = dyn_cast<scf::IfOp>(block->getParentOp());
    if (!tokenBranch || tokenBranch->getBlock() != outer ||
        block->getParent() != &tokenBranch.getElseRegion() ||
        !splat->isBeforeInBlock(tokenBranch))
      return false;
    if (llvm::any_of(splat->getUsers(), [block](Operation *user) {
          return user->getBlock() != block;
        }))
      return false;
    consumer = block;
    return true;
  }

  void relocate(scf::IfOp coarse, triton::ReduceOp total,
                arith::MulFOp threshold) {
    Operation *first = &consumer->front();
    OpBuilder b(first);
    auto restore = b.create<scf::IfOp>(threshold.getLoc(), b.getF32Type(),
                                       coarse.getCondition(), true);
    b.setInsertionPointToStart(&restore.getThenRegion().front());
    IRMapping mapping;
    b.clone(*total, mapping);
    Operation *product = b.clone(*threshold, mapping);
    b.create<scf::YieldOp>(threshold.getLoc(), product->getResults());
    b.setInsertionPointToStart(&restore.getElseRegion().front());
    b.create<scf::YieldOp>(threshold.getLoc(), coarse.getResult(2));
    subtract->setOperand(0, restore.getResult(0));
    subtract->moveBefore(first);
    clamp->moveBefore(first);
    splat->moveBefore(first);
  }
};

void rewrite(triton::ReduceOp prefix, bool deferTotal) {
  if (!combinesArguments<arith::AddFOp>(prefix))
    return;
  auto prefixValues = prefix.getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!prefixValues ||
      !matchPattern(prefixValues.getFalseValue(), m_AnyZeroFloat()))
    return;
  // The false arm must be +0: it guarantees the original prefix sum also has
  // positive zero when every selected weight is either +0 or -0.
  auto zeroConstant =
      prefixValues.getFalseValue().getDefiningOp<arith::ConstantOp>();
  auto zeroElements =
      zeroConstant ? dyn_cast<DenseFPElementsAttr>(zeroConstant.getValue())
                   : nullptr;
  if (!zeroElements || !zeroElements.isSplat() ||
      zeroElements.getSplatValue<APFloat>().isNegative())
    return;
  Value weights = prefixValues.getTrueValue();
  auto type = dyn_cast<RankedTensorType>(weights.getType());
  if (!type || type.getRank() != 1 || !type.hasStaticShape() ||
      type.getEncoding() || !type.getElementType().isF32())
    return;
  int64_t n = type.getNumElements();
  if (n < 2 || n > 32768)
    return;
  auto prefixMask = prefixValues.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!prefixMask || prefixMask.getPredicate() != arith::CmpIPredicate::slt)
    return;
  auto indices = prefixMask.getLhs().getDefiningOp<triton::MakeRangeOp>();
  auto selectedSplat = prefixMask.getRhs().getDefiningOp<triton::SplatOp>();
  if (!indices || indices.getStart() != 0 || indices.getEnd() != n ||
      !selectedSplat)
    return;
  auto selected = selectedSplat.getSrc().getDefiningOp<arith::MinSIOp>();
  if (!selected || !selected.getType().isInteger(32))
    return;
  Value countValue = selected.getLhs(), capValue = selected.getRhs();
  int64_t cap;
  if (!constantInt(capValue, cap)) {
    std::swap(countValue, capValue);
    if (!constantInt(capValue, cap))
      return;
  }
  auto count = countValue.getDefiningOp<triton::ReduceOp>();
  if (!combinesArguments<arith::AddIOp>(count))
    return;
  auto extension = count.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  auto masked =
      extension ? extension.getIn().getDefiningOp<arith::AndIOp>() : nullptr;
  if (!extension)
    return;
  Value comparisonValue = masked ? masked.getLhs() : extension.getIn();
  Value activeValue = masked ? masked.getRhs() : Value();
  auto comparison = comparisonValue.getDefiningOp<arith::CmpFOp>();
  if (!comparison && masked) {
    std::swap(comparisonValue, activeValue);
    comparison = comparisonValue.getDefiningOp<arith::CmpFOp>();
  }
  int64_t m = n;
  if (activeValue && !isAllTrue(activeValue)) {
    auto active = activeValue.getDefiningOp<arith::CmpIOp>();
    if (!active || active.getPredicate() != arith::CmpIPredicate::slt ||
        active.getLhs() != indices.getResult() ||
        !constantInt(active.getRhs(), m))
      return;
  }
  if (!comparison || comparison.getPredicate() != arith::CmpFPredicate::OLE ||
      m < 1 || m > n || cap != m - 1)
    return;
  auto scan = comparison.getLhs().getDefiningOp<triton::ScanOp>();
  auto thresholdSplat = comparison.getRhs().getDefiningOp<triton::SplatOp>();
  if (!combinesArguments<arith::AddFOp>(scan) || scan.getReverse() ||
      scan.getOperand(0) != weights || !thresholdSplat)
    return;
  auto threshold = thresholdSplat.getSrc().getDefiningOp<arith::MulFOp>();
  if (!threshold || !threshold.getType().isF32())
    return;
  auto total = threshold.getLhs().getDefiningOp<triton::ReduceOp>();
  if (!combinesArguments<arith::AddFOp>(total) ||
      total.getOperand(0) != weights)
    total = threshold.getRhs().getDefiningOp<triton::ReduceOp>();
  if (!combinesArguments<arith::AddFOp>(total) ||
      total.getOperand(0) != weights)
    return;

  llvm::SmallPtrSet<Operation *, 16> ops{
      scan,          comparison, extension,    count, selected,
      selectedSplat, prefixMask, prefixValues, prefix};
  if (masked)
    ops.insert(masked);
  for (Operation *op : ops) {
    if (op->getBlock() != prefix->getBlock())
      return;
    for (Operation *user : op->getUsers()) {
      if (ops.contains(user))
        continue;
      if (op != selected && op != prefix)
        return;
      if (user->getBlock() != prefix->getBlock() ||
          user->isBeforeInBlock(prefix))
        return;
    }
  }
  DeferredTarget deferred;
  bool lazy =
      deferTotal && deferred.match(prefix, total, threshold, thresholdSplat);
  if (lazy) {
    ops.insert(total);
    ops.insert(threshold);
    ops.insert(thresholdSplat);
  }
  SmallVector<Operation *> ordered;
  for (Operation &op : *prefix->getBlock())
    if (ops.contains(&op))
      ordered.push_back(&op);
  OpBuilder b(prefix);
  Location loc = prefix.getLoc();
  auto ints = RankedTensorType::get(type.getShape(), b.getI32Type());
  auto tc = [&](int32_t value) -> Value {
    return b.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(ints, b.getI32IntegerAttr(value)));
  };
  auto ci = [&](int32_t value) -> Value {
    return b.create<arith::ConstantIntOp>(loc, value, 32);
  };
  auto cmpI = [&](arith::CmpIPredicate predicate, Value lhs,
                  Value rhs) -> Value {
    return b.create<arith::CmpIOp>(loc, predicate, lhs, rhs);
  };
  Value bits = b.create<triton::BitcastOp>(loc, ints, weights);
  Value magnitude = b.create<arith::AndIOp>(loc, bits, tc(0x7fffffff));
  Value isZero = cmpI(arith::CmpIPredicate::eq, magnitude, tc(0));
  Value delta = b.create<arith::SubIOp>(loc, bits, tc(0x00800000));
  Value supported = cmpI(arith::CmpIPredicate::ult, delta, tc(0x7f000000));
  Value item = b.create<arith::AddIOp>(loc, indices, tc(n));
  Value encoded = b.create<arith::SelectOp>(loc, supported, item, tc(2 * n));
  encoded = b.create<arith::SelectOp>(loc, isZero, tc(0), encoded);
  auto summary = b.create<triton::ReduceOp>(loc, ValueRange{encoded}, 0);
  {
    OpBuilder::InsertionGuard insertion(b);
    auto *body = new Block();
    summary.getCombineOp().push_back(body);
    body->addArguments({b.getI32Type(), b.getI32Type()}, {loc, loc});
    b.setInsertionPointToStart(body);
    Value sum = b.create<arith::AddIOp>(loc, body->getArgument(0),
                                        body->getArgument(1));
    b.create<triton::ReduceReturnOp>(loc, ValueRange{sum});
  }
  Value code = summary->getResult(0);
  Value empty = cmpI(arith::CmpIPredicate::eq, code, ci(0));
  Value sparse = cmpI(arith::CmpIPredicate::ult, code, ci(2 * n));
  Value floatZero = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.));
  Value guard;
  if (lazy) {
    // A positive normal w times this upper bound is at least eight binary32
    // spacings below w, even at the smallest normal. Rounding the product
    // cannot make it equal to w. The sparse scan therefore crosses at its
    // single supported index. Both signs of zero produce the empty case.
    Value scale = threshold.getLhs() == total->getResult(0)
                      ? threshold.getRhs()
                      : threshold.getLhs();
    Value upper =
        b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0x1.ffffep-1f));
    Value ge = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE, scale,
                                       floatZero);
    Value le =
        b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLE, scale, upper);
    guard = b.create<arith::AndIOp>(loc, sparse, ge);
    guard = b.create<arith::AndIOp>(loc, guard, le);
  } else {
    Value nonnegative = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE,
                                                threshold, floatZero);
    Value belowTotal = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT,
                                               threshold, total->getResult(0));
    Value interior = b.create<arith::OrIOp>(loc, empty, belowTotal);
    guard = b.create<arith::AndIOp>(loc, sparse, nonnegative);
    guard = b.create<arith::AndIOp>(loc, guard, interior);
  }
  SmallVector<Type> results{b.getI32Type(), b.getF32Type()};
  if (lazy)
    results.push_back(b.getF32Type());
  auto branch = b.create<scf::IfOp>(loc, results, guard, true);
  branch->setAttr(bishengir::sampler::kCoarseSelection, b.getUnitAttr());
  auto externalUser = [&](OpOperand &use) {
    return !ops.contains(use.getOwner());
  };
  selected.getResult().replaceUsesWithIf(branch.getResult(0), externalUser);
  prefix->getResult(0).replaceUsesWithIf(branch.getResult(1), externalUser);
  {
    OpBuilder::InsertionGuard insertion(b);
    b.setInsertionPointToStart(&branch.getThenRegion().front());
    Value index = b.create<arith::SubIOp>(loc, code, ci(n));
    Value bounded = b.create<arith::MinSIOp>(loc, index, capValue);
    Value result = b.create<arith::SelectOp>(loc, empty, capValue, bounded);
    SmallVector<Value> direct{result, floatZero};
    SmallVector<Value> fallback{selected.getResult(), prefix->getResult(0)};
    if (lazy) {
      direct.push_back(floatZero);
      fallback.push_back(threshold.getResult());
    }
    b.create<scf::YieldOp>(loc, direct);
    b.setInsertionPointToStart(&branch.getElseRegion().front());
    auto yield = b.create<scf::YieldOp>(loc, fallback);
    for (Operation *op : ordered)
      op->moveBefore(yield);
  }
  if (lazy)
    deferred.relocate(branch, total, threshold);
}

struct CoarseCrossingPass
    : public PassWrapper<CoarseCrossingPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CoarseCrossingPass)
  explicit CoarseCrossingPass(bool deferTotal = false)
      : deferTotal(deferTotal) {}
  bool deferTotal;
  StringRef getArgument() const final { return "guard-coarse-cdf-crossing"; }
  StringRef getDescription() const final {
    return "Fuse singleton coarse scan/count/prefix queries with exact "
           "fallback";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect>();
  }
  void runOnOperation() override {
    getOperation().walk([](scf::IfOp branch) {
      branch->removeAttr(bishengir::sampler::kCoarseSelection);
    });
    SmallVector<triton::ReduceOp> reductions;
    getOperation().walk([&](triton::ReduceOp op) { reductions.push_back(op); });
    for (auto reduction : reductions)
      rewrite(reduction, deferTotal);
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
bishengir::sampler::createDeferredCoarseCrossingPass() {
  return std::make_unique<CoarseCrossingPass>(true);
}
