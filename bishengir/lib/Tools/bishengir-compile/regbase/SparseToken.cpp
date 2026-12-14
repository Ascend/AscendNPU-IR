//===- SparseToken.cpp - Guard fine token selection ------------------===//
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

bool isMinusOne(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  auto elements = c ? dyn_cast<DenseIntElementsAttr>(c.getValue()) : nullptr;
  return elements && elements.isSplat() &&
         elements.getSplatValue<APInt>().isAllOnes();
}

// Peel one optional active-lane mask from an ordered fp comparison.
arith::CmpFOp compare(Value predicate, arith::CmpFPredicate kind, Value &mask) {
  if (auto a = predicate.getDefiningOp<arith::AndIOp>()) {
    Value rhs = a.getRhs();
    predicate = a.getLhs();
    if (!predicate.getDefiningOp<arith::CmpFOp>())
      std::swap(predicate, rhs);
    mask = rhs;
  }
  auto c = predicate.getDefiningOp<arith::CmpFOp>();
  return c && c.getPredicate() == kind ? c : nullptr;
}

bool isNonnegativeCut(Value v) {
  auto max = v.getDefiningOp<arith::MaxNumFOp>();
  // maxnumf(x, +0) also yields zero when x is NaN.
  return max && (matchPattern(max.getLhs(), m_AnyZeroFloat()) ||
                 matchPattern(max.getRhs(), m_AnyZeroFloat()));
}

void rewrite(arith::SelectOp pick) {
  auto inRange = pick.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!inRange || inRange.getPredicate() != arith::CmpIPredicate::slt ||
      inRange.getLhs() != pick.getTrueValue() || !pick.getType().isInteger(32))
    return;
  auto count = pick.getTrueValue().getDefiningOp<triton::ReduceOp>();
  auto last = pick.getFalseValue().getDefiningOp<triton::ReduceOp>();
  if (!combinesArguments<arith::AddIOp>(count) ||
      !combinesArguments<arith::MaxSIOp>(last))
    return;
  auto ext = count.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  auto lastOrInvalid = last.getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!ext || !lastOrInvalid || !isMinusOne(lastOrInvalid.getFalseValue()))
    return;
  auto indices =
      lastOrInvalid.getTrueValue().getDefiningOp<triton::MakeRangeOp>();
  Value countMask, lastMask;
  auto le = compare(ext.getIn(), arith::CmpFPredicate::OLE, countMask);
  auto gt = compare(lastOrInvalid.getCondition(), arith::CmpFPredicate::OGT,
                    lastMask);
  if (!le || !gt || !indices || countMask != lastMask ||
      !matchPattern(gt.getRhs(), m_AnyZeroFloat()))
    return;
  auto scan = le.getLhs().getDefiningOp<triton::ScanOp>();
  auto cut = le.getRhs().getDefiningOp<triton::SplatOp>();
  if (!cut || !combinesArguments<arith::AddFOp>(scan) || scan.getReverse() ||
      scan.getOperand(0) != gt.getLhs())
    return;
  Value weights = gt.getLhs();
  auto ty = dyn_cast<RankedTensorType>(weights.getType());
  if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() || ty.getEncoding() ||
      !ty.getElementType().isF32())
    return;
  int64_t n = ty.getNumElements();
  if (indices.getStart() != 0 || indices.getEnd() != n || n < 2 || n > 32768)
    return;
  llvm::SmallPtrSet<Operation *, 16> ops{
      scan, le, ext, count, gt, lastOrInvalid, last, inRange, pick};
  if (countMask) {
    ops.insert(ext.getIn().getDefiningOp());
    ops.insert(lastOrInvalid.getCondition().getDefiningOp());
  }
  for (auto *op : ops) {
    if (op->getBlock() != pick->getBlock())
      return;
    if (op != pick && llvm::any_of(op->getUsers(), [&](Operation *user) {
          return !ops.contains(user);
        }))
      return;
  }
  SmallVector<Operation *> ordered;
  for (Operation &op : *pick->getBlock())
    if (ops.contains(&op))
      ordered.push_back(&op);
  OpBuilder b(pick);
  auto loc = pick.getLoc();
  auto ints = RankedTensorType::get(ty.getShape(), b.getI32Type());
  auto tc = [&](int32_t v) -> Value {
    return b.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(ints, b.getI32IntegerAttr(v)));
  };
  auto cmpI = [&](arith::CmpIPredicate p, Value a, Value d) -> Value {
    return b.create<arith::CmpIOp>(loc, p, a, d);
  };
  // Zero contributes nothing. Exactly one finite positive normal contributes
  // N + index. Multiple supported values or any exceptional lane yield >= 2N.
  // 2 * N * N <= 2^31, so the unsigned comparison cannot wrap.
  Value bits = b.create<triton::BitcastOp>(loc, ints, weights);
  Value delta = b.create<arith::SubIOp>(loc, bits, tc(0x00800000));
  Value supported = cmpI(arith::CmpIPredicate::ult, delta, tc(0x7f000000));
  Value zero = tc(0), invalid = tc(2 * n);
  Value other = b.create<arith::SelectOp>(
      loc, cmpI(arith::CmpIPredicate::eq, bits, zero), zero, invalid);
  Value item = b.create<arith::AddIOp>(loc, indices, tc(n));
  Value encoded = b.create<arith::SelectOp>(loc, supported, item, other);
  if (countMask)
    encoded = b.create<arith::SelectOp>(loc, countMask, encoded, invalid);
  auto sum = b.create<triton::ReduceOp>(loc, ValueRange{encoded}, 0);
  {
    OpBuilder::InsertionGuard insertion(b);
    auto *body = new Block();
    sum.getCombineOp().push_back(body);
    body->addArguments({b.getI32Type(), b.getI32Type()}, {loc, loc});
    b.setInsertionPointToStart(body);
    Value total = b.create<arith::AddIOp>(loc, body->getArgument(0),
                                          body->getArgument(1));
    b.create<triton::ReduceReturnOp>(loc, ValueRange{total});
  }
  Value length = b.create<arith::ConstantIntOp>(loc, n, 32);
  Value twice = b.create<arith::ConstantIntOp>(loc, n * 2, 32);
  Value code = sum->getResult(0);
  Value guard = cmpI(arith::CmpIPredicate::ult, code, twice);
  Value full = cmpI(arith::CmpIPredicate::eq, inRange.getRhs(), length);
  guard = b.create<arith::AndIOp>(loc, guard, full);
  if (!isNonnegativeCut(cut.getSrc())) {
    Value z = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.));
    Value nonnegative = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE,
                                                cut.getSrc(), z);
    guard = b.create<arith::AndIOp>(loc, guard, nonnegative);
  }
  auto branch =
      b.create<scf::IfOp>(loc, TypeRange{b.getI32Type()}, guard, true);
  branch->setAttr(bishengir::sampler::kFineSelection, b.getUnitAttr());
  pick.getResult().replaceAllUsesWith(branch.getResult(0));
  b.setInsertionPointToStart(&branch.getThenRegion().front());
  Value unsupportedIndex = b.create<arith::ConstantIntOp>(loc, -1, 32);
  Value singletonIndex = b.create<arith::SubIOp>(loc, code, length);
  Value nonempty = cmpI(arith::CmpIPredicate::uge, code, length);
  Value result = b.create<arith::SelectOp>(loc, nonempty, singletonIndex,
                                           unsupportedIndex);
  b.create<scf::YieldOp>(loc, result);
  b.setInsertionPointToStart(&branch.getElseRegion().front());
  auto yield = b.create<scf::YieldOp>(loc, pick.getResult());
  for (Operation *op : ordered)
    op->moveBefore(yield);
}

struct SparseTokenPass
    : public PassWrapper<SparseTokenPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SparseTokenPass)
  StringRef getArgument() const final {
    return "sparse-crossing-with-last-positive";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<scf::SCFDialect, arith::ArithDialect>();
  }
  void runOnOperation() override {
    getOperation().walk([](scf::IfOp branch) {
      branch->removeAttr(bishengir::sampler::kFineSelection);
    });
    SmallVector<arith::SelectOp> selects;
    getOperation().walk(
        [&](arith::SelectOp select) { selects.push_back(select); });
    for (auto select : selects)
      rewrite(select);
  }
};
} // namespace
std::unique_ptr<mlir::Pass> bishengir::sampler::createSparseTokenPass() {
  return std::make_unique<SparseTokenPass>();
}
