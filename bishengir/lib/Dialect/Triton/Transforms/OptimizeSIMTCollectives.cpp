//===- OptimizeSIMTCollectives.cpp - Optimize SIMT collectives --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Optimizes closed 1D `#ttg.blocked` collective (`tt.scan` + scalar
// `tt.reduce`) slices at the TTGIR layer for single-warp SIMT execution on
// Ascend 950 (`ttg.num-warps == 1`, `ttg.threads-per-warp == 32`) while
// strictly honoring caller/autotuner launch directives (`num_warps` and
// `super_block_factor`):
//   1. Strip-mines closed wide 1D `tt.make_range(0, N)` scan+reduction slices
//      into register-resident `scf.for` tile loops (`T = 256`, 8 elements/lane
//      in a 32-lane warp), sinking single-use fallback reductions into cold
//      `scf.if` branches and fast-skipping all-`+0.0f` tiles via an IEEE-754
//      bit-exact `maxui(bitcast(w)) == 0` guard.
//   2. Widens accompanying masked sub-warp 1D `tt.make_range(0, P)` collective
//      slices (`2 <= P < 32`) to 32 lanes when inactive lanes are provably
//      masked to algebraic identities.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Triton/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#define DEBUG_TYPE "optimize-simt-collectives"

namespace bishengir {
namespace triton {
#define GEN_PASS_DEF_OPTIMIZESIMTCOLLECTIVES
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace {
using namespace mlir;

enum class CombinerKind {
  AddF,
  AddI,
  MaxSI,
  MinSI,
  MaxUI,
  MinUI,
  OrI,
  XorI,
  AndI,
};

static std::optional<CombinerKind>
classifyCombinerOp(Operation *op, bool *isStrictIEEEAddF = nullptr) {
  if (auto addf = dyn_cast<arith::AddFOp>(op)) {
    if (isStrictIEEEAddF)
      *isStrictIEEEAddF = (addf.getFastmath() == arith::FastMathFlags::none);
    return CombinerKind::AddF;
  }
  if (auto addi = dyn_cast<arith::AddIOp>(op)) {
    if (addi.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return std::nullopt;
    return CombinerKind::AddI;
  }
  if (isa<arith::MaxSIOp>(op))
    return CombinerKind::MaxSI;
  if (isa<arith::MinSIOp>(op))
    return CombinerKind::MinSI;
  if (isa<arith::MaxUIOp>(op))
    return CombinerKind::MaxUI;
  if (isa<arith::MinUIOp>(op))
    return CombinerKind::MinUI;
  if (isa<arith::OrIOp>(op))
    return CombinerKind::OrI;
  if (isa<arith::XOrIOp>(op))
    return CombinerKind::XorI;
  if (isa<arith::AndIOp>(op))
    return CombinerKind::AndI;
  return std::nullopt;
}

static bool matchSimpleCombiner(Region &region, CombinerKind &kind,
                                Type &scalarTy,
                                bool *isStrictIEEEAddF = nullptr) {
  if (!region.hasOneBlock())
    return false;
  Block &body = region.front();
  if (body.getNumArguments() != 2 || !llvm::hasNItems(body, 2))
    return false;
  Operation &comb = body.front();
  Operation *term = body.getTerminator();
  if (!isa<mlir::triton::ReduceReturnOp, mlir::triton::ScanReturnOp>(term))
    return false;
  if (comb.getNumOperands() != 2 || comb.getNumResults() != 1 ||
      comb.getOperand(0) != body.getArgument(0) ||
      comb.getOperand(1) != body.getArgument(1) ||
      term->getNumOperands() != 1 || term->getOperand(0) != comb.getResult(0))
    return false;
  auto classified = classifyCombinerOp(&comb, isStrictIEEEAddF);
  if (!classified)
    return false;
  Type ty = comb.getResult(0).getType();
  if (*classified == CombinerKind::AddF) {
    if (!ty.isF32())
      return false;
  } else {
    if (!ty.isSignlessInteger(32) && !ty.isSignlessInteger(64))
      return false;
  }
  kind = *classified;
  scalarTy = ty;
  return true;
}

static Value createCombinerBinaryOp(OpBuilder &b, Location loc,
                                    CombinerKind kind, Value lhs, Value rhs) {
  switch (kind) {
  case CombinerKind::AddF:
    return b.create<arith::AddFOp>(loc, lhs, rhs);
  case CombinerKind::AddI:
    return b.create<arith::AddIOp>(loc, lhs, rhs);
  case CombinerKind::MaxSI:
    return b.create<arith::MaxSIOp>(loc, lhs, rhs);
  case CombinerKind::MinSI:
    return b.create<arith::MinSIOp>(loc, lhs, rhs);
  case CombinerKind::MaxUI:
    return b.create<arith::MaxUIOp>(loc, lhs, rhs);
  case CombinerKind::MinUI:
    return b.create<arith::MinUIOp>(loc, lhs, rhs);
  case CombinerKind::OrI:
    return b.create<arith::OrIOp>(loc, lhs, rhs);
  case CombinerKind::XorI:
    return b.create<arith::XOrIOp>(loc, lhs, rhs);
  case CombinerKind::AndI:
    return b.create<arith::AndIOp>(loc, lhs, rhs);
  }
  llvm_unreachable("unhandled CombinerKind");
}

static TypedAttr getCombinerIdentityAttr(OpBuilder &b, CombinerKind kind,
                                         Type scalarTy) {
  if (kind == CombinerKind::AddF)
    return b.getF32FloatAttr(-0.0f);
  unsigned width = scalarTy.getIntOrFloatBitWidth();
  APInt val(width, 0);
  switch (kind) {
  case CombinerKind::AddI:
  case CombinerKind::MaxUI:
  case CombinerKind::OrI:
  case CombinerKind::XorI:
    val = APInt::getZero(width);
    break;
  case CombinerKind::MaxSI:
    val = APInt::getSignedMinValue(width);
    break;
  case CombinerKind::MinSI:
    val = APInt::getSignedMaxValue(width);
    break;
  case CombinerKind::MinUI:
  case CombinerKind::AndI:
    val = APInt::getAllOnes(width);
    break;
  case CombinerKind::AddF:
    llvm_unreachable("unexpected float combiner in integer identity");
  }
  return b.getIntegerAttr(scalarTy, val);
}

static Value buildReduce1D(OpBuilder &b, Location loc, Value input,
                           CombinerKind kind, Type scalarTy) {
  auto red = b.create<mlir::triton::ReduceOp>(loc, ValueRange{input}, 0);
  OpBuilder::InsertionGuard guard(b);
  auto *body = new Block();
  red.getCombineOp().push_back(body);
  body->addArguments({scalarTy, scalarTy}, {loc, loc});
  b.setInsertionPointToStart(body);
  Value combined = createCombinerBinaryOp(b, loc, kind, body->getArgument(0),
                                          body->getArgument(1));
  b.create<mlir::triton::ReduceReturnOp>(loc, ValueRange{combined});
  return red->getResult(0);
}

static Value buildScan1D(OpBuilder &b, Location loc, Value input,
                         CombinerKind kind, Type scalarTy) {
  auto scan = b.create<mlir::triton::ScanOp>(loc, ValueRange{input}, 0,
                                             /*reverse=*/false);
  OpBuilder::InsertionGuard guard(b);
  auto *body = new Block();
  scan.getCombineOp().push_back(body);
  body->addArguments({scalarTy, scalarTy}, {loc, loc});
  b.setInsertionPointToStart(body);
  Value combined = createCombinerBinaryOp(b, loc, kind, body->getArgument(0),
                                          body->getArgument(1));
  b.create<mlir::triton::ScanReturnOp>(loc, ValueRange{combined});
  return scan->getResult(0);
}

//===----------------------------------------------------------------------===//
// TTGIR Single-Warp 1D Blocked Layout & Ancestor Dominance Helpers
//===----------------------------------------------------------------------===//

static bool isValidSingleWarp1DEncoding(Attribute enc, bool requireBlocked) {
  if (!enc)
    return !requireBlocked;
  auto blocked = dyn_cast<mlir::triton::gpu::BlockedEncodingAttr>(enc);
  if (!blocked)
    return false;
  auto spt = blocked.getSizePerThread();
  auto tpw = blocked.getThreadsPerWarp();
  auto wpc = blocked.getWarpsPerCTA();
  auto ord = blocked.getOrder();
  if (spt.size() != 1 || tpw.size() != 1 || wpc.size() != 1 || ord.size() != 1)
    return false;
  if (spt[0] < 1 || tpw[0] != 32 || wpc[0] != 1 || ord[0] != 0)
    return false;
  if (auto cta = blocked.getCTALayout()) {
    auto ctasPerCGA = cta.getCTAsPerCGA();
    auto ctaSplit = cta.getCTASplitNum();
    if (ctasPerCGA.size() != 1 || ctaSplit.size() != 1 || ctasPerCGA[0] != 1 ||
        ctaSplit[0] != 1)
      return false;
  }
  return true;
}

static Attribute adapt1DEncoding(Attribute enc, int64_t newExtent) {
  if (!enc)
    return Attribute();
  auto blocked = cast<mlir::triton::gpu::BlockedEncodingAttr>(enc);
  SmallVector<unsigned, 1> spt(blocked.getSizePerThread().begin(),
                               blocked.getSizePerThread().end());
  auto tpw = blocked.getThreadsPerWarp();
  auto wpc = blocked.getWarpsPerCTA();
  int64_t threads = static_cast<int64_t>(tpw[0]) * static_cast<int64_t>(wpc[0]);
  if (threads > 0 && newExtent >= threads &&
      static_cast<int64_t>(spt[0]) * threads > newExtent) {
    spt[0] = static_cast<unsigned>(newExtent / threads);
    return mlir::triton::gpu::BlockedEncodingAttr::get(
        enc.getContext(), spt, tpw, wpc, blocked.getOrder(),
        blocked.getCTALayout());
  }
  return enc;
}

static RankedTensorType make1DTensorType(Type elemTy, int64_t extent,
                                         Attribute enc) {
  return RankedTensorType::get({extent}, elemTy, enc);
}

static bool isAny1DTensorOfExtent(Type ty, int64_t extent) {
  auto rtt = dyn_cast<RankedTensorType>(ty);
  return rtt && rtt.hasStaticShape() && rtt.getRank() == 1 &&
         rtt.getDimSize(0) == extent;
}

static bool is1DTensorOfExtent(Type ty, int64_t extent, Attribute expectedEnc) {
  auto rtt = dyn_cast<RankedTensorType>(ty);
  return rtt && rtt.hasStaticShape() && rtt.getRank() == 1 &&
         rtt.getDimSize(0) == extent && rtt.getEncoding() == expectedEnc;
}

static Type replace1DExtent(Type ty, int64_t oldExt, int64_t newExt,
                            Attribute oldEnc, Attribute newEnc) {
  if (is1DTensorOfExtent(ty, oldExt, oldEnc)) {
    auto rtt = cast<RankedTensorType>(ty);
    return make1DTensorType(rtt.getElementType(), newExt, newEnc);
  }
  return ty;
}

static bool blockDominatesOrEquals(Block *domBlock, Block *targetBlock) {
  for (Block *cur = targetBlock; cur != nullptr;
       cur = cur->getParentOp() ? cur->getParentOp()->getBlock() : nullptr) {
    if (cur == domBlock)
      return true;
  }
  return false;
}

static bool hasUnsupportedShapedType(Operation *op, Attribute expectedEnc) {
  auto badType = [&](Type ty) -> bool {
    if (isa<ShapedType>(ty)) {
      auto rtt = dyn_cast<RankedTensorType>(ty);
      if (!rtt || !rtt.hasStaticShape() || rtt.getRank() != 1 ||
          rtt.getEncoding() != expectedEnc)
        return true;
    }
    return false;
  };
  for (Type ty : op->getOperandTypes())
    if (badType(ty))
      return true;
  for (Type ty : op->getResultTypes())
    if (badType(ty))
      return true;
  for (Region &reg : op->getRegions())
    for (Block &blk : reg) {
      for (BlockArgument arg : blk.getArguments())
        if (badType(arg.getType()))
          return true;
      for (Operation &inner : blk)
        if (hasUnsupportedShapedType(&inner, expectedEnc))
          return true;
    }
  return false;
}

static bool opTouchesExtent(Operation *op, int64_t extent) {
  for (Type ty : op->getOperandTypes())
    if (isAny1DTensorOfExtent(ty, extent))
      return true;
  for (Type ty : op->getResultTypes())
    if (isAny1DTensorOfExtent(ty, extent))
      return true;
  for (Region &reg : op->getRegions())
    for (Block &blk : reg)
      for (Operation &inner : blk)
        if (opTouchesExtent(&inner, extent))
          return true;
  return false;
}

static bool isSplatDenseConstantOfExtent(Operation *op, int64_t extent,
                                         Attribute expectedEnc) {
  auto cst = dyn_cast<arith::ConstantOp>(op);
  if (!cst || !is1DTensorOfExtent(cst.getType(), extent, expectedEnc))
    return false;
  auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
  return dense && dense.isSplat();
}

static Value cloneResizedSplatConstant(OpBuilder &b, arith::ConstantOp cst,
                                       int64_t newExtent, Attribute newEnc) {
  auto oldRtt = cast<RankedTensorType>(cst.getType());
  auto newRtt = make1DTensorType(oldRtt.getElementType(), newExtent, newEnc);
  auto dense = cast<DenseElementsAttr>(cst.getValue());
  Attribute splatVal = dense.getSplatValue<Attribute>();
  auto newDense = DenseElementsAttr::get(newRtt, splatVal);
  return b.create<arith::ConstantOp>(cst.getLoc(), newRtt, newDense);
}

static bool isTileablePointwiseOp(Operation *op, int64_t extent,
                                  Attribute expectedEnc) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1)
    return false;
  if (isa<arith::ConstantOp>(op))
    return false;
  bool supported = false;
  if (isa<arith::ArithDialect, math::MathDialect>(op->getDialect())) {
    supported = true;
  } else if (isa<mlir::triton::AddPtrOp, mlir::triton::BitcastOp,
                 mlir::triton::SplatOp>(op)) {
    supported = true;
  } else if (auto load = dyn_cast<mlir::triton::LoadOp>(op)) {
    supported = !load.getIsVolatile();
  }
  if (!supported)
    return false;

  for (Type ty : op->getOperandTypes()) {
    if (isa<ShapedType>(ty) && !is1DTensorOfExtent(ty, extent, expectedEnc))
      return false;
  }
  return is1DTensorOfExtent(op->getResult(0).getType(), extent, expectedEnc);
}

static bool isHoistableScalarOp(Operation *op) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1)
    return false;
  for (Type ty : op->getOperandTypes())
    if (isa<ShapedType>(ty))
      return false;
  if (isa<ShapedType>(op->getResult(0).getType()))
    return false;
  return isa<arith::ArithDialect, math::MathDialect>(op->getDialect()) ||
         isa<mlir::triton::AddPtrOp>(op);
}

static bool isPlusZeroF32Splat(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return false;
  auto dense = dyn_cast<DenseFPElementsAttr>(cst.getValue());
  if (!dense || !dense.isSplat())
    return false;
  APFloat val = dense.getSplatValue<APFloat>();
  return val.isZero() && !val.isNegative();
}

static std::optional<int64_t> getSplatI32Constant(Value v) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  if (!cst)
    return std::nullopt;
  auto dense = dyn_cast<DenseIntElementsAttr>(cst.getValue());
  if (!dense || !dense.isSplat())
    return std::nullopt;
  APInt val = dense.getSplatValue<APInt>();
  if (val.getBitWidth() != 32)
    return std::nullopt;
  return val.getSExtValue();
}

//===----------------------------------------------------------------------===//
// Sub-Warp Masked 1D Collective Widening (2 <= P < 32 -> 32)
//===----------------------------------------------------------------------===//

static bool tryWidenSubWarpExtent(Block &block, int64_t extent,
                                  int64_t targetWidth, bool requireBlocked) {
  if (extent < 2 || extent >= targetWidth || !llvm::isPowerOf2_64(extent))
    return false;

  SmallVector<mlir::triton::MakeRangeOp> rangeOps;
  for (Operation &op : block) {
    if (auto mr = dyn_cast<mlir::triton::MakeRangeOp>(&op)) {
      if (mr.getStart() == 0 && mr.getEnd() == extent &&
          isAny1DTensorOfExtent(mr.getType(), extent))
        rangeOps.push_back(mr);
    }
  }
  if (rangeOps.size() != 1)
    return false;
  mlir::triton::MakeRangeOp rangeOp = rangeOps.front();
  Attribute sliceEnc = rangeOp.getType().getEncoding();
  if (!isValidSingleWarp1DEncoding(sliceEnc, requireBlocked))
    return false;
  Attribute targetEnc = adapt1DEncoding(sliceEnc, targetWidth);
  Value rangeVal = rangeOp.getResult();

  SmallVector<Operation *> sliceOps;
  llvm::SmallPtrSet<Operation *, 32> sliceSet;
  SmallVector<mlir::triton::ReduceOp> reduceOps;
  llvm::SmallPtrSet<Operation *, 8> reduceSet;

  for (Operation &op : block) {
    if (!opTouchesExtent(&op, extent))
      continue;
    if (hasUnsupportedShapedType(&op, sliceEnc))
      return false;
    if (&op == rangeOp.getOperation() ||
        isSplatDenseConstantOfExtent(&op, extent, sliceEnc) ||
        isTileablePointwiseOp(&op, extent, sliceEnc)) {
      sliceOps.push_back(&op);
      sliceSet.insert(&op);
      continue;
    }
    if (auto scan = dyn_cast<mlir::triton::ScanOp>(&op)) {
      CombinerKind kind;
      Type scalarTy;
      bool strictAddF = false;
      if (scan.getReverse() || scan.getAxis() != 0 ||
          scan.getNumOperands() != 1 || scan.getNumResults() != 1 ||
          !is1DTensorOfExtent(scan.getOperand(0).getType(), extent, sliceEnc) ||
          !matchSimpleCombiner(scan.getCombineOp(), kind, scalarTy,
                               &strictAddF) ||
          kind != CombinerKind::AddF || !strictAddF)
        return false;
      sliceOps.push_back(&op);
      sliceSet.insert(&op);
      continue;
    }
    if (auto red = dyn_cast<mlir::triton::ReduceOp>(&op)) {
      CombinerKind kind;
      Type scalarTy;
      if (red.getAxis() != 0 || red.getNumOperands() != 1 ||
          red.getNumResults() != 1 ||
          !is1DTensorOfExtent(red.getOperand(0).getType(), extent, sliceEnc) ||
          !matchSimpleCombiner(red.getCombineOp(), kind, scalarTy) ||
          (kind != CombinerKind::AddF && kind != CombinerKind::AddI))
        return false;
      sliceOps.push_back(&op);
      sliceSet.insert(&op);
      reduceOps.push_back(red);
      reduceSet.insert(&op);
      continue;
    }
    return false;
  }

  if (reduceOps.empty())
    return false;

  // Collect any dominating ancestor-block splat constants (e.g. hoisted to
  // `tt.func` entry block above `SIMTAutoBlockify`'s `scf.for`) referenced by
  // `sliceOps`, and reject external non-constant shaped operands.
  SmallVector<arith::ConstantOp> ancestorCstOps;
  llvm::SmallPtrSet<Operation *, 8> ancestorCstSet;
  for (Operation *op : sliceOps) {
    for (Value operand : op->getOperands()) {
      if (!isa<ShapedType>(operand.getType()))
        continue;
      if (!is1DTensorOfExtent(operand.getType(), extent, sliceEnc))
        return false;
      Operation *def = operand.getDefiningOp();
      if (!def)
        return false;
      if (sliceSet.contains(def))
        continue;
      if (def->getBlock() != &block &&
          blockDominatesOrEquals(def->getBlock(), &block) &&
          isSplatDenseConstantOfExtent(def, extent, sliceEnc)) {
        if (ancestorCstSet.insert(def).second)
          ancestorCstOps.push_back(cast<arith::ConstantOp>(def));
        continue;
      }
      return false;
    }
  }

  for (Operation *op : sliceOps) {
    if (reduceSet.contains(op))
      continue;
    for (Operation *user : op->getUsers())
      if (!sliceSet.contains(user))
        return false;
  }

  llvm::DenseSet<Value> validMasks;
  llvm::DenseSet<Value> zeroPaddedVecs;
  for (arith::ConstantOp cst : ancestorCstOps) {
    if (isPlusZeroF32Splat(cst.getResult()))
      zeroPaddedVecs.insert(cst.getResult());
  }
  for (Operation *op : sliceOps) {
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      if (isPlusZeroF32Splat(cst.getResult()))
        zeroPaddedVecs.insert(cst.getResult());
    } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      if ((cmp.getPredicate() == arith::CmpIPredicate::slt ||
           cmp.getPredicate() == arith::CmpIPredicate::ult) &&
          cmp.getLhs() == rangeVal) {
        if (auto m = getSplatI32Constant(cmp.getRhs());
            m && *m >= 1 && *m <= extent)
          validMasks.insert(cmp.getResult());
      } else if ((cmp.getPredicate() == arith::CmpIPredicate::sgt ||
                  cmp.getPredicate() == arith::CmpIPredicate::ugt) &&
                 cmp.getRhs() == rangeVal) {
        if (auto m = getSplatI32Constant(cmp.getLhs());
            m && *m >= 1 && *m <= extent)
          validMasks.insert(cmp.getResult());
      }
    }
  }
  if (validMasks.empty())
    return false;

  for (Operation *op : sliceOps) {
    if (auto load = dyn_cast<mlir::triton::LoadOp>(op)) {
      if (!load.getMask() || !load.getOther() ||
          !validMasks.contains(load.getMask()) ||
          !zeroPaddedVecs.contains(load.getOther()))
        return false;
      zeroPaddedVecs.insert(load.getResult());
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      if (zeroPaddedVecs.contains(sel.getTrueValue()) &&
          zeroPaddedVecs.contains(sel.getFalseValue()))
        zeroPaddedVecs.insert(sel.getResult());
    }
  }

  for (mlir::triton::ReduceOp red : reduceOps) {
    CombinerKind kind;
    Type scalarTy;
    (void)matchSimpleCombiner(red.getCombineOp(), kind, scalarTy);
    if (kind == CombinerKind::AddF) {
      if (!zeroPaddedVecs.contains(red.getOperand(0)))
        return false;
    } else if (kind == CombinerKind::AddI) {
      auto ext = red.getOperand(0).getDefiningOp<arith::ExtUIOp>();
      if (!ext || !sliceSet.contains(ext.getOperation()))
        return false;
      auto srcRtt = dyn_cast<RankedTensorType>(ext.getIn().getType());
      if (!srcRtt || !srcRtt.getElementType().isInteger(1))
        return false;
      Value pred = ext.getIn();
      if (!validMasks.contains(pred)) {
        auto andOp = pred.getDefiningOp<arith::AndIOp>();
        if (!andOp || !sliceSet.contains(andOp.getOperation()) ||
            (!validMasks.contains(andOp.getLhs()) &&
             !validMasks.contains(andOp.getRhs())))
          return false;
      }
    }
  }

  IRMapping mapping;
  for (arith::ConstantOp cst : ancestorCstOps) {
    OpBuilder cstBuilder(cst);
    Value newCst =
        cloneResizedSplatConstant(cstBuilder, cst, targetWidth, targetEnc);
    mapping.map(cst.getResult(), newCst);
  }
  for (Operation *op : sliceOps) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    if (op == rangeOp.getOperation()) {
      auto newRtt = make1DTensorType(b.getI32Type(), targetWidth, targetEnc);
      Value newRange =
          b.create<mlir::triton::MakeRangeOp>(loc, newRtt, 0, targetWidth);
      mapping.map(rangeVal, newRange);
      continue;
    }
    if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
      Value newCst = cloneResizedSplatConstant(b, cst, targetWidth, targetEnc);
      mapping.map(cst.getResult(), newCst);
      continue;
    }
    if (auto scan = dyn_cast<mlir::triton::ScanOp>(op)) {
      CombinerKind kind;
      Type scalarTy;
      (void)matchSimpleCombiner(scan.getCombineOp(), kind, scalarTy);
      Value newScan = buildScan1D(
          b, loc, mapping.lookupOrDefault(scan.getOperand(0)), kind, scalarTy);
      mapping.map(scan->getResult(0), newScan);
      continue;
    }
    if (auto red = dyn_cast<mlir::triton::ReduceOp>(op)) {
      CombinerKind kind;
      Type scalarTy;
      (void)matchSimpleCombiner(red.getCombineOp(), kind, scalarTy);
      Value newRed = buildReduce1D(
          b, loc, mapping.lookupOrDefault(red.getOperand(0)), kind, scalarTy);
      red->getResult(0).replaceAllUsesWith(newRed);
      continue;
    }
    Operation *cloned = b.clone(*op, mapping);
    for (Value res : cloned->getResults())
      res.setType(replace1DExtent(res.getType(), extent, targetWidth, sliceEnc,
                                  targetEnc));
    for (unsigned i = 0, e = op->getNumResults(); i < e; ++i)
      mapping.map(op->getResult(i), cloned->getResult(i));
  }

  for (auto it = sliceOps.rbegin(); it != sliceOps.rend(); ++it)
    (*it)->erase();
  for (arith::ConstantOp cst : ancestorCstOps)
    if (cst->use_empty())
      cst.erase();
  return true;
}

//===----------------------------------------------------------------------===//
// Wide 1D Scan-Slice Strip-Mining + Cold Fallback Sinking + Zero-Tile Skip
//===----------------------------------------------------------------------===//

struct ZeroSkipIdiom {
  Value cutScalar;
  std::optional<std::pair<Value, int32_t>> affineBound;
  Value maskOrig;
  llvm::SmallPtrSet<Operation *, 8> postScanOps;
};

static std::optional<ZeroSkipIdiom>
matchZeroSkipCountIdiom(mlir::triton::ScanOp scanOp,
                        mlir::triton::ReduceOp redOp, Value rangeVal,
                        const llvm::SmallPtrSet<Operation *, 32> &bodySet) {
  CombinerKind scanKind, redKind;
  Type scanTy, redTy;
  bool strictAddF = false;
  if (!matchSimpleCombiner(scanOp.getCombineOp(), scanKind, scanTy,
                           &strictAddF) ||
      scanKind != CombinerKind::AddF || !strictAddF ||
      !matchSimpleCombiner(redOp.getCombineOp(), redKind, redTy) ||
      redKind != CombinerKind::AddI || !redTy.isSignlessInteger(32))
    return std::nullopt;

  auto extOp = redOp.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  if (!extOp || !bodySet.contains(extOp.getOperation()))
    return std::nullopt;
  auto extSrcTy = dyn_cast<RankedTensorType>(extOp.getIn().getType());
  if (!extSrcTy || !extSrcTy.getElementType().isInteger(1))
    return std::nullopt;

  ZeroSkipIdiom idiom;
  idiom.postScanOps.insert(extOp.getOperation());

  Value predVal = extOp.getIn();
  arith::CmpFOp cmpOp = nullptr;
  if (auto andOp = predVal.getDefiningOp<arith::AndIOp>()) {
    if (!bodySet.contains(andOp.getOperation()))
      return std::nullopt;
    idiom.postScanOps.insert(andOp.getOperation());
    auto lhsCmp = andOp.getLhs().getDefiningOp<arith::CmpFOp>();
    auto rhsCmp = andOp.getRhs().getDefiningOp<arith::CmpFOp>();
    if (lhsCmp && lhsCmp.getPredicate() == arith::CmpFPredicate::OLE &&
        lhsCmp.getLhs() == scanOp->getResult(0)) {
      cmpOp = lhsCmp;
      idiom.maskOrig = andOp.getRhs();
    } else if (rhsCmp && rhsCmp.getPredicate() == arith::CmpFPredicate::OLE &&
               rhsCmp.getLhs() == scanOp->getResult(0)) {
      cmpOp = rhsCmp;
      idiom.maskOrig = andOp.getLhs();
    } else {
      return std::nullopt;
    }
  } else {
    cmpOp = predVal.getDefiningOp<arith::CmpFOp>();
  }

  if (!cmpOp || !bodySet.contains(cmpOp.getOperation()) ||
      cmpOp.getPredicate() != arith::CmpFPredicate::OLE ||
      cmpOp.getLhs() != scanOp->getResult(0))
    return std::nullopt;
  idiom.postScanOps.insert(cmpOp.getOperation());

  auto cutSplat = cmpOp.getRhs().getDefiningOp<mlir::triton::SplatOp>();
  if (!cutSplat || !bodySet.contains(cutSplat.getOperation()))
    return std::nullopt;
  idiom.cutScalar = cutSplat.getSrc();
  idiom.postScanOps.insert(cutSplat.getOperation());

  if (idiom.maskOrig) {
    if (auto maskCmp = idiom.maskOrig.getDefiningOp<arith::CmpIOp>()) {
      if (bodySet.contains(maskCmp.getOperation()) &&
          maskCmp.getPredicate() == arith::CmpIPredicate::slt) {
        if (auto bound = getSplatI32Constant(maskCmp.getRhs());
            bound && *bound >= std::numeric_limits<int32_t>::min() &&
            *bound <= std::numeric_limits<int32_t>::max()) {
          if (auto addOp = maskCmp.getLhs().getDefiningOp<arith::AddIOp>()) {
            if (bodySet.contains(addOp.getOperation())) {
              Value other =
                  addOp.getLhs() == rangeVal
                      ? addOp.getRhs()
                      : (addOp.getRhs() == rangeVal ? addOp.getLhs() : Value());
              if (other) {
                if (auto sp = other.getDefiningOp<mlir::triton::SplatOp>()) {
                  if (bodySet.contains(sp.getOperation()) &&
                      sp.getSrc().getType().isSignlessInteger(32))
                    idiom.affineBound = std::make_pair(
                        sp.getSrc(), static_cast<int32_t>(*bound));
                }
              }
            }
          } else if (maskCmp.getLhs() == rangeVal) {
            idiom.affineBound =
                std::make_pair(Value(), static_cast<int32_t>(*bound));
          }
        }
      }
    }
  }

  return idiom;
}

static bool isSupportedTiledIfOp(scf::IfOp ifOp, int64_t extent,
                                 Attribute expectedEnc) {
  if (ifOp.getNumResults() != 1 || ifOp.getElseRegion().empty() ||
      !is1DTensorOfExtent(ifOp.getResult(0).getType(), extent, expectedEnc) ||
      !ifOp.getThenRegion().hasOneBlock() ||
      !ifOp.getElseRegion().hasOneBlock())
    return false;

  for (Block *arm : {ifOp.thenBlock(), ifOp.elseBlock()}) {
    for (Operation &inner : arm->without_terminator()) {
      if (opTouchesExtent(&inner, extent)) {
        if (!isSplatDenseConstantOfExtent(&inner, extent, expectedEnc) &&
            !isTileablePointwiseOp(&inner, extent, expectedEnc))
          return false;
      } else {
        if (!isHoistableScalarOp(&inner))
          return false;
      }
    }
    auto yieldOp = dyn_cast<scf::YieldOp>(arm->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1 ||
        !is1DTensorOfExtent(yieldOp.getOperand(0).getType(), extent,
                            expectedEnc))
      return false;
  }
  return true;
}

static SmallVector<Operation *>
backwardSliceWithin(ArrayRef<Value> seeds,
                    ArrayRef<Operation *> orderedCandidates,
                    const llvm::SmallPtrSet<Operation *, 32> &candidateSet) {
  llvm::SmallPtrSet<Operation *, 32> visited;
  SmallVector<Value> worklist(seeds.begin(), seeds.end());
  while (!worklist.empty()) {
    Value val = worklist.pop_back_val();
    Operation *def = val.getDefiningOp();
    if (!def || !candidateSet.contains(def) || !visited.insert(def).second)
      continue;
    llvm::append_range(worklist, def->getOperands());
    if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
      for (Block *arm : {ifOp.thenBlock(), ifOp.elseBlock()})
        for (Operation &inner : *arm)
          llvm::append_range(worklist, inner.getOperands());
    }
  }
  SmallVector<Operation *> result;
  for (Operation *op : orderedCandidates)
    if (visited.contains(op))
      result.push_back(op);
  return result;
}

static void emitTiledSequence(ArrayRef<Operation *> ops, int64_t extent,
                              int64_t tileSize, Attribute sliceEnc,
                              Attribute tileEnc, OpBuilder &loopBuilder,
                              OpBuilder &hoistBuilder, IRMapping &mapping) {
  for (Operation *op : ops) {
    // Keep `tt.splat` of uniform scalars/pointers inside the loop body rather
    // than hoisting 256-lane vectors across loads; scalar values stay in
    // uniform registers and fold directly into base+offset addressing.
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      Type tiledResTy = replace1DExtent(ifOp.getResult(0).getType(), extent,
                                        tileSize, sliceEnc, tileEnc);
      Value condMapped = mapping.lookupOrDefault(ifOp.getCondition());
      auto newIf = loopBuilder.create<scf::IfOp>(
          ifOp.getLoc(), TypeRange{tiledResTy}, condMapped,
          /*withElseRegion=*/true);

      auto emitArm = [&](Block *srcArm, Block *dstArm) {
        IRMapping armMap = mapping;
        OpBuilder::InsertionGuard guard(loopBuilder);
        loopBuilder.setInsertionPointToStart(dstArm);
        for (Operation &inner : srcArm->without_terminator()) {
          if (auto cst = dyn_cast<arith::ConstantOp>(&inner)) {
            Value newCst =
                cloneResizedSplatConstant(hoistBuilder, cst, tileSize, tileEnc);
            armMap.map(cst.getResult(), newCst);
            continue;
          }
          Operation *cloned = loopBuilder.clone(inner, armMap);
          for (Value res : cloned->getResults())
            res.setType(replace1DExtent(res.getType(), extent, tileSize,
                                        sliceEnc, tileEnc));
          for (unsigned i = 0, e = inner.getNumResults(); i < e; ++i)
            armMap.map(inner.getResult(i), cloned->getResult(i));
        }
        auto oldYield = cast<scf::YieldOp>(srcArm->getTerminator());
        loopBuilder.create<scf::YieldOp>(
            oldYield.getLoc(),
            ValueRange{armMap.lookupOrDefault(oldYield.getOperand(0))});
      };

      emitArm(ifOp.thenBlock(), newIf.thenBlock());
      emitArm(ifOp.elseBlock(), newIf.elseBlock());
      mapping.map(ifOp.getResult(0), newIf.getResult(0));
      continue;
    }

    Operation *cloned = loopBuilder.clone(*op, mapping);
    for (Value res : cloned->getResults())
      res.setType(
          replace1DExtent(res.getType(), extent, tileSize, sliceEnc, tileEnc));
    for (unsigned i = 0, e = op->getNumResults(); i < e; ++i)
      mapping.map(op->getResult(i), cloned->getResult(i));
  }
}

static bool isReadOnlyInterleavedScalarOp(Operation *op) {
  if (isa<arith::ConstantOp>(op))
    return true;
  if (isa<arith::ArithDialect, math::MathDialect>(op->getDialect()))
    return !llvm::any_of(op->getOperandTypes(), [](Type ty) {
      return isa<ShapedType>(ty);
    }) && !llvm::any_of(op->getResultTypes(), [](Type ty) {
      return isa<ShapedType>(ty);
    });
  if (isa<mlir::triton::AddPtrOp>(op))
    return !isa<ShapedType>(op->getResult(0).getType());
  if (auto load = dyn_cast<mlir::triton::LoadOp>(op))
    return !load.getIsVolatile() &&
           !isa<ShapedType>(load.getResult().getType());
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (llvm::any_of(ifOp->getResultTypes(),
                     [](Type ty) { return isa<ShapedType>(ty); }))
      return false;
    for (Region &reg : ifOp->getRegions())
      for (Block &blk : reg)
        for (Operation &inner : blk.without_terminator())
          if (!isReadOnlyInterleavedScalarOp(&inner))
            return false;
    return true;
  }
  return false;
}

struct ColdSinkInfo {
  mlir::triton::ReduceOp redOp;
  arith::SelectOp selectOp;
  bool isTrueArm;
  SmallVector<Operation *> sliceOps;
};

static void emitStripMinedPhase(Operation *insertAnchor, Location loc,
                                int64_t extent, int64_t tileSize,
                                Attribute sliceEnc, Attribute tileEnc,
                                Value rangeVal,
                                ArrayRef<arith::ConstantOp> phaseCsts,
                                ArrayRef<Operation *> hotBodyAndScanOps,
                                ArrayRef<mlir::triton::ScanOp> phaseScanOps,
                                ArrayRef<mlir::triton::ReduceOp> hotReduceOps,
                                MutableArrayRef<ColdSinkInfo> coldSinks,
                                const std::optional<ZeroSkipIdiom> &zeroSkip,
                                ArrayRef<Operation *> blockOps) {
  OpBuilder hoistBuilder(insertAnchor);

  IRMapping baseMap;
  for (arith::ConstantOp cst : phaseCsts) {
    Value resized =
        cloneResizedSplatConstant(hoistBuilder, cst, tileSize, tileEnc);
    baseMap.map(cst.getResult(), resized);
  }

  Value c0I32 = hoistBuilder.create<arith::ConstantIntOp>(loc, 0, 32);
  Value cStepI32 = hoistBuilder.create<arith::ConstantIntOp>(loc, tileSize, 32);
  Value cEndI32 = hoistBuilder.create<arith::ConstantIntOp>(loc, extent, 32);
  auto tileI32Ty =
      make1DTensorType(hoistBuilder.getI32Type(), tileSize, tileEnc);
  Value baseRange = hoistBuilder.create<mlir::triton::MakeRangeOp>(
      loc, tileI32Ty, 0, tileSize);
  Value cstLastLane = hoistBuilder.create<arith::ConstantOp>(
      loc, tileI32Ty,
      DenseElementsAttr::get(tileI32Ty,
                             hoistBuilder.getI32IntegerAttr(tileSize - 1)));

  SmallVector<Value> initArgs;
  struct ScanState {
    CombinerKind kind;
    Type scalarTy;
    Value zVec;
    unsigned iterIdx;
  };
  struct ReduceState {
    CombinerKind kind;
    Type scalarTy;
    unsigned iterIdx;
  };
  llvm::DenseMap<Operation *, ScanState> scanStates;
  llvm::DenseMap<Operation *, ReduceState> reduceStates;

  for (mlir::triton::ScanOp scan : phaseScanOps) {
    CombinerKind kind;
    Type scalarTy;
    (void)matchSimpleCombiner(scan.getCombineOp(), kind, scalarTy);
    TypedAttr identAttr = getCombinerIdentityAttr(hoistBuilder, kind, scalarTy);
    Value initVal = hoistBuilder.create<arith::ConstantOp>(loc, identAttr);
    auto vecTy = make1DTensorType(scalarTy, tileSize, tileEnc);
    Value zVec = hoistBuilder.create<arith::ConstantOp>(
        loc, vecTy, DenseElementsAttr::get(vecTy, identAttr));
    unsigned idx = initArgs.size();
    initArgs.push_back(initVal);
    scanStates[scan.getOperation()] = ScanState{kind, scalarTy, zVec, idx};
  }
  for (mlir::triton::ReduceOp red : hotReduceOps) {
    CombinerKind kind;
    Type scalarTy;
    (void)matchSimpleCombiner(red.getCombineOp(), kind, scalarTy);
    TypedAttr identAttr = getCombinerIdentityAttr(hoistBuilder, kind, scalarTy);
    Value initVal = hoistBuilder.create<arith::ConstantOp>(loc, identAttr);
    unsigned idx = initArgs.size();
    initArgs.push_back(initVal);
    reduceStates[red.getOperation()] = ReduceState{kind, scalarTy, idx};
  }

  OpBuilder mainBuilder(insertAnchor);
  auto hotFor =
      mainBuilder.create<scf::ForOp>(loc, c0I32, cEndI32, cStepI32, initArgs);
  hoistBuilder.setInsertionPoint(hotFor);

  {
    OpBuilder loopBuilder = OpBuilder::atBlockBegin(hotFor.getBody());
    Value iv = hotFor.getInductionVar();
    Value ivSplat =
        loopBuilder.create<mlir::triton::SplatOp>(loc, tileI32Ty, iv);
    Value tileOffs = loopBuilder.create<arith::AddIOp>(loc, ivSplat, baseRange);

    IRMapping hotMap = baseMap;
    hotMap.map(rangeVal, tileOffs);
    SmallVector<Value> nextIterVals(initArgs.size());

    if (zeroSkip) {
      mlir::triton::ScanOp sOp = phaseScanOps.front();
      mlir::triton::ReduceOp rOp = hotReduceOps.front();
      const ScanState &sState = scanStates[sOp.getOperation()];
      const ReduceState &rState = reduceStates[rOp.getOperation()];

      SmallVector<Operation *> preScanOps;
      SmallVector<Operation *> postScanOps;
      for (Operation *op : hotBodyAndScanOps) {
        if (op == sOp.getOperation())
          continue;
        if (zeroSkip->postScanOps.contains(op))
          postScanOps.push_back(op);
        else
          preScanOps.push_back(op);
      }

      emitTiledSequence(preScanOps, extent, tileSize, sliceEnc, tileEnc,
                        loopBuilder, hoistBuilder, hotMap);

      Value posZeroF32 = hoistBuilder.create<arith::ConstantOp>(
          loc, hoistBuilder.getF32FloatAttr(0.0f));
      Value boundScalar;
      if (zeroSkip->affineBound) {
        boundScalar = hoistBuilder.create<arith::ConstantIntOp>(
            loc, zeroSkip->affineBound->second, 32);
      }

      Value wTiled = hotMap.lookupOrDefault(sOp.getOperand(0));
      Value carryArg = hotFor.getRegionIterArgs()[sState.iterIdx];
      Value accArg = hotFor.getRegionIterArgs()[rState.iterIdx];

      Value bits =
          loopBuilder.create<mlir::triton::BitcastOp>(loc, tileI32Ty, wTiled);
      Value maxu = buildReduce1D(loopBuilder, loc, bits, CombinerKind::MaxUI,
                                 loopBuilder.getI32Type());
      Value isAllZero = loopBuilder.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, maxu, c0I32);

      auto stepIf = loopBuilder.create<scf::IfOp>(
          loc, TypeRange{loopBuilder.getF32Type(), loopBuilder.getI32Type()},
          isAllZero, /*withElseRegion=*/true);

      // Fast path: all 256 lanes are bitwise +0.0f (0x00000000).
      {
        OpBuilder thenB = OpBuilder::atBlockBegin(stepIf.thenBlock());
        Value zCarry = thenB.create<arith::AddFOp>(loc, carryArg, posZeroF32);
        Value zLe = thenB.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLE,
                                                zCarry, zeroSkip->cutScalar);
        Value zCnt;
        if (!zeroSkip->maskOrig) {
          zCnt = thenB.create<arith::SelectOp>(loc, zLe, cStepI32, c0I32);
        } else if (zeroSkip->affineBound) {
          // Compute `clamp(bound - (base + iv), 0, tileSize)` in i64 so signed
          // 32-bit bases never wrap around.
          Type i64Ty = thenB.getI64Type();
          Value iv64 = thenB.create<arith::ExtSIOp>(loc, i64Ty, iv);
          Value gStart64 = iv64;
          if (zeroSkip->affineBound->first) {
            Value base64 = thenB.create<arith::ExtSIOp>(
                loc, i64Ty, zeroSkip->affineBound->first);
            gStart64 = thenB.create<arith::AddIOp>(loc, base64, iv64);
          }
          Value bound64 = thenB.create<arith::ExtSIOp>(loc, i64Ty, boundScalar);
          Value step64 = thenB.create<arith::ConstantIntOp>(loc, tileSize, 64);
          Value zero64 = thenB.create<arith::ConstantIntOp>(loc, 0, 64);
          Value rem64 = thenB.create<arith::SubIOp>(loc, bound64, gStart64);
          Value mn64 = thenB.create<arith::MinSIOp>(loc, rem64, step64);
          Value valid64 = thenB.create<arith::MaxSIOp>(loc, mn64, zero64);
          Value valid32 =
              thenB.create<arith::TruncIOp>(loc, thenB.getI32Type(), valid64);
          zCnt = thenB.create<arith::SelectOp>(loc, zLe, valid32, c0I32);
        } else {
          Value maskTiled = hotMap.lookupOrDefault(zeroSkip->maskOrig);
          auto cntIf = thenB.create<scf::IfOp>(
              loc, TypeRange{thenB.getI32Type()}, zLe, /*withElseRegion=*/true);
          {
            OpBuilder ctB = OpBuilder::atBlockBegin(cntIf.thenBlock());
            Value mExt = ctB.create<arith::ExtUIOp>(loc, tileI32Ty, maskTiled);
            Value mRed = buildReduce1D(ctB, loc, mExt, CombinerKind::AddI,
                                       ctB.getI32Type());
            ctB.create<scf::YieldOp>(loc, ValueRange{mRed});
          }
          {
            OpBuilder cfB = OpBuilder::atBlockBegin(cntIf.elseBlock());
            cfB.create<scf::YieldOp>(loc, ValueRange{c0I32});
          }
          zCnt = cntIf.getResult(0);
        }
        Value zNextAcc = thenB.create<arith::AddIOp>(loc, accArg, zCnt);
        thenB.create<scf::YieldOp>(loc, ValueRange{zCarry, zNextAcc});
      }

      // Exact path: run full 256-lane scan + carry + count reduction.
      {
        OpBuilder elseB = OpBuilder::atBlockBegin(stepIf.elseBlock());
        auto tileF32Ty =
            make1DTensorType(elseB.getF32Type(), tileSize, tileEnc);
        Value localScan = buildScan1D(elseB, loc, wTiled, CombinerKind::AddF,
                                      elseB.getF32Type());
        Value carrySplat =
            elseB.create<mlir::triton::SplatOp>(loc, tileF32Ty, carryArg);
        Value cdf = elseB.create<arith::AddFOp>(loc, carrySplat, localScan);
        Value isLastLane = elseB.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, baseRange, cstLastLane);
        Value lastSel =
            elseB.create<arith::SelectOp>(loc, isLastLane, cdf, sState.zVec);
        Value nextCarry = buildReduce1D(elseB, loc, lastSel, CombinerKind::AddF,
                                        elseB.getF32Type());

        IRMapping elseMap = hotMap;
        elseMap.map(sOp->getResult(0), cdf);
        emitTiledSequence(postScanOps, extent, tileSize, sliceEnc, tileEnc,
                          elseB, hoistBuilder, elseMap);
        Value redIn = elseMap.lookupOrDefault(rOp.getOperand(0));
        Value tileCnt = buildReduce1D(elseB, loc, redIn, CombinerKind::AddI,
                                      elseB.getI32Type());
        Value nextAcc = elseB.create<arith::AddIOp>(loc, accArg, tileCnt);
        elseB.create<scf::YieldOp>(loc, ValueRange{nextCarry, nextAcc});
      }

      nextIterVals[sState.iterIdx] = stepIf.getResult(0);
      nextIterVals[rState.iterIdx] = stepIf.getResult(1);
    } else {
      // General multi-collective strip-mined loop body.
      SmallVector<Operation *> orderedHotOps;
      llvm::SmallPtrSet<Operation *, 32> hotBodySet(hotBodyAndScanOps.begin(),
                                                    hotBodyAndScanOps.end());
      llvm::SmallPtrSet<Operation *, 8> hotRedSet;
      for (mlir::triton::ReduceOp red : hotReduceOps)
        hotRedSet.insert(red.getOperation());
      for (Operation *op : blockOps)
        if (hotBodySet.contains(op) || hotRedSet.contains(op))
          orderedHotOps.push_back(op);

      for (Operation *op : orderedHotOps) {
        if (auto scan = dyn_cast<mlir::triton::ScanOp>(op)) {
          const ScanState &sState = scanStates[op];
          Value carryArg = hotFor.getRegionIterArgs()[sState.iterIdx];
          Value inTiled = hotMap.lookupOrDefault(scan.getOperand(0));
          Value localScan = buildScan1D(loopBuilder, loc, inTiled, sState.kind,
                                        sState.scalarTy);
          auto vecTy = make1DTensorType(sState.scalarTy, tileSize, tileEnc);
          Value carrySplat =
              loopBuilder.create<mlir::triton::SplatOp>(loc, vecTy, carryArg);
          Value cdf = createCombinerBinaryOp(loopBuilder, loc, sState.kind,
                                             carrySplat, localScan);
          Value isLastLane = loopBuilder.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, baseRange, cstLastLane);
          Value lastSel = loopBuilder.create<arith::SelectOp>(loc, isLastLane,
                                                              cdf, sState.zVec);
          Value nextCarry = buildReduce1D(loopBuilder, loc, lastSel,
                                          sState.kind, sState.scalarTy);
          hotMap.map(scan->getResult(0), cdf);
          nextIterVals[sState.iterIdx] = nextCarry;
          continue;
        }
        if (auto red = dyn_cast<mlir::triton::ReduceOp>(op)) {
          const ReduceState &rState = reduceStates[op];
          Value accArg = hotFor.getRegionIterArgs()[rState.iterIdx];
          Value inTiled = hotMap.lookupOrDefault(red.getOperand(0));
          Value tileRed = buildReduce1D(loopBuilder, loc, inTiled, rState.kind,
                                        rState.scalarTy);
          nextIterVals[rState.iterIdx] = createCombinerBinaryOp(
              loopBuilder, loc, rState.kind, accArg, tileRed);
          continue;
        }
        emitTiledSequence({op}, extent, tileSize, sliceEnc, tileEnc,
                          loopBuilder, hoistBuilder, hotMap);
      }
    }

    loopBuilder.setInsertionPointToEnd(hotFor.getBody());
    loopBuilder.create<scf::YieldOp>(loc, nextIterVals);
  }

  for (mlir::triton::ReduceOp red : hotReduceOps) {
    unsigned resIdx = reduceStates[red.getOperation()].iterIdx;
    red->getResult(0).replaceAllUsesWith(hotFor.getResult(resIdx));
  }

  // Emit cold demand-driven `scf.if` branches for sunk fallback reductions.
  for (ColdSinkInfo &cold : coldSinks) {
    CombinerKind kind;
    Type scalarTy;
    (void)matchSimpleCombiner(cold.redOp.getCombineOp(), kind, scalarTy);
    TypedAttr identAttr = getCombinerIdentityAttr(hoistBuilder, kind, scalarTy);
    Value coldInit = hoistBuilder.create<arith::ConstantOp>(loc, identAttr);

    OpBuilder selBuilder(cold.selectOp);
    Location selLoc = cold.selectOp.getLoc();
    Value cond = cold.selectOp.getCondition();
    Value hotArmVal = cold.isTrueArm ? cold.selectOp.getFalseValue()
                                     : cold.selectOp.getTrueValue();

    auto coldIf = selBuilder.create<scf::IfOp>(selLoc, TypeRange{scalarTy},
                                               cond, /*withElseRegion=*/true);

    Block *coldArm = cold.isTrueArm ? coldIf.thenBlock() : coldIf.elseBlock();
    Block *hotArm = cold.isTrueArm ? coldIf.elseBlock() : coldIf.thenBlock();

    {
      OpBuilder hotArmB = OpBuilder::atBlockBegin(hotArm);
      hotArmB.create<scf::YieldOp>(selLoc, ValueRange{hotArmVal});
    }
    {
      OpBuilder coldArmB = OpBuilder::atBlockBegin(coldArm);
      auto coldFor = coldArmB.create<scf::ForOp>(
          selLoc, c0I32, cEndI32, cStepI32, ValueRange{coldInit});
      {
        OpBuilder cLoopB = OpBuilder::atBlockBegin(coldFor.getBody());
        Value civ = coldFor.getInductionVar();
        Value civSplat =
            cLoopB.create<mlir::triton::SplatOp>(selLoc, tileI32Ty, civ);
        Value cOffs = cLoopB.create<arith::AddIOp>(selLoc, civSplat, baseRange);

        IRMapping coldMap = baseMap;
        coldMap.map(rangeVal, cOffs);
        emitTiledSequence(cold.sliceOps, extent, tileSize, sliceEnc, tileEnc,
                          cLoopB, hoistBuilder, coldMap);
        Value coldIn = coldMap.lookupOrDefault(cold.redOp.getOperand(0));
        Value cTileRed = buildReduce1D(cLoopB, selLoc, coldIn, kind, scalarTy);
        Value cNext = createCombinerBinaryOp(
            cLoopB, selLoc, kind, coldFor.getRegionIterArgs()[0], cTileRed);
        cLoopB.setInsertionPointToEnd(coldFor.getBody());
        cLoopB.create<scf::YieldOp>(selLoc, ValueRange{cNext});
      }
      coldArmB.setInsertionPointToEnd(coldArm);
      coldArmB.create<scf::YieldOp>(selLoc, ValueRange{coldFor.getResult(0)});
    }

    cold.selectOp.getResult().replaceAllUsesWith(coldIf.getResult(0));
    cold.selectOp.erase();
  }
}

static bool tryStripMineRange(Block &block, mlir::triton::MakeRangeOp rangeOp,
                              int64_t tileSize, int64_t minExtent,
                              bool requireBlocked, bool dryRun = false) {
  int64_t extent = rangeOp.getEnd();
  if (rangeOp.getStart() != 0 || extent < minExtent || extent <= tileSize ||
      extent % tileSize != 0 || !llvm::isPowerOf2_64(extent) ||
      !llvm::isPowerOf2_64(tileSize) ||
      !isAny1DTensorOfExtent(rangeOp.getType(), extent))
    return false;

  Attribute sliceEnc = rangeOp.getType().getEncoding();
  if (!isValidSingleWarp1DEncoding(sliceEnc, requireBlocked))
    return false;
  Attribute tileEnc = adapt1DEncoding(sliceEnc, tileSize);

  SmallVector<Operation *> blockOps;
  llvm::DenseMap<Operation *, unsigned> opPos;
  for (Operation &op : block) {
    opPos[&op] = blockOps.size();
    blockOps.push_back(&op);
  }

  auto ancestorInBlock = [&](Operation *user) -> Operation * {
    while (user && user->getBlock() != &block)
      user = user->getParentOp();
    return user;
  };

  Value rangeVal = rangeOp.getResult();

  // 1. Forward tensor cone from `rangeOp`, stopping at scalar `tt.reduce`s.
  llvm::SmallPtrSet<Operation *, 32> tensorSet;
  llvm::SmallPtrSet<Operation *, 8> reduceSet;
  tensorSet.insert(rangeOp.getOperation());
  SmallVector<Value> fwdWorklist = {rangeVal};

  while (!fwdWorklist.empty()) {
    Value val = fwdWorklist.pop_back_val();
    for (Operation *rawUser : val.getUsers()) {
      Operation *topUser = ancestorInBlock(rawUser);
      if (!topUser)
        return false;
      if (auto red = dyn_cast<mlir::triton::ReduceOp>(topUser)) {
        CombinerKind kind;
        Type scalarTy;
        if (topUser != rawUser || red.getAxis() != 0 ||
            red.getNumOperands() != 1 || red.getNumResults() != 1 ||
            !is1DTensorOfExtent(red.getOperand(0).getType(), extent,
                                sliceEnc) ||
            !matchSimpleCombiner(red.getCombineOp(), kind, scalarTy))
          return false;
        reduceSet.insert(topUser);
        continue;
      }
      if (topUser->getNumResults() == 0)
        return false;
      if (tensorSet.insert(topUser).second) {
        for (Value res : topUser->getResults()) {
          if (!is1DTensorOfExtent(res.getType(), extent, sliceEnc))
            return false;
          fwdWorklist.push_back(res);
        }
      }
    }
  }

  if (reduceSet.empty())
    return false;

  // 2. Backward shaped-operand closure (recognizing splat constants in `block`
  //    and in dominating ancestor blocks such as `tt.func` entry block).
  llvm::SmallPtrSet<Operation *, 16> cstSet;
  SmallVector<arith::ConstantOp> ancestorCstOps;
  SmallVector<Value> bwdWorklist;
  auto enqueueShapedOperands = [&](Operation *op) {
    for (Value operand : op->getOperands())
      if (isa<ShapedType>(operand.getType()))
        bwdWorklist.push_back(operand);
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      for (Block *arm : {ifOp.thenBlock(), ifOp.elseBlock()})
        for (Operation &inner : *arm)
          for (Value operand : inner.getOperands())
            if (isa<ShapedType>(operand.getType()))
              bwdWorklist.push_back(operand);
    }
  };

  for (Operation *op : tensorSet)
    if (op != rangeOp.getOperation())
      enqueueShapedOperands(op);
  for (Operation *op : reduceSet)
    enqueueShapedOperands(op);

  while (!bwdWorklist.empty()) {
    Value v = bwdWorklist.pop_back_val();
    if (!is1DTensorOfExtent(v.getType(), extent, sliceEnc))
      return false;
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (def->getBlock() != &block) {
      if (blockDominatesOrEquals(def->getBlock(), &block) &&
          isSplatDenseConstantOfExtent(def, extent, sliceEnc)) {
        if (cstSet.insert(def).second)
          ancestorCstOps.push_back(cast<arith::ConstantOp>(def));
        continue;
      }
      Operation *topDef = ancestorInBlock(def);
      if (!topDef || !tensorSet.contains(topDef))
        return false;
      continue;
    }
    if (def == rangeOp.getOperation() || tensorSet.contains(def) ||
        cstSet.contains(def))
      continue;
    if (isSplatDenseConstantOfExtent(def, extent, sliceEnc)) {
      cstSet.insert(def);
      continue;
    }
    if (isa<mlir::triton::MakeRangeOp>(def))
      return false;
    if (tensorSet.insert(def).second)
      enqueueShapedOperands(def);
  }

  // 3. Verify forward closure on all non-constant tensor ops & classify ops.
  for (Operation *op : tensorSet) {
    for (Operation *rawUser : op->getUsers()) {
      Operation *topUser = ancestorInBlock(rawUser);
      if (!topUser ||
          (!tensorSet.contains(topUser) && !reduceSet.contains(topUser)))
        return false;
    }
  }

  SmallVector<arith::ConstantOp> cstOps(ancestorCstOps.begin(),
                                        ancestorCstOps.end());
  SmallVector<Operation *> bodyAndScanOps;
  llvm::SmallPtrSet<Operation *, 32> bodyAndScanSet;
  llvm::SmallPtrSet<Operation *, 32> pureBodySet;
  SmallVector<mlir::triton::ScanOp> scanOps;
  llvm::SmallPtrSet<Operation *, 4> scanSet;
  SmallVector<mlir::triton::ReduceOp> reduceOps;
  unsigned firstSliceIdx = blockOps.size();
  unsigned lastSliceIdx = 0;

  for (unsigned idx = 0, e = blockOps.size(); idx < e; ++idx) {
    Operation *op = blockOps[idx];
    if (cstSet.contains(op)) {
      cstOps.push_back(cast<arith::ConstantOp>(op));
      continue;
    }
    if (!tensorSet.contains(op) && !reduceSet.contains(op))
      continue;
    if (hasUnsupportedShapedType(op, sliceEnc))
      return false;
    firstSliceIdx = std::min(firstSliceIdx, idx);
    lastSliceIdx = std::max(lastSliceIdx, idx);
    if (op == rangeOp.getOperation())
      continue;
    if (reduceSet.contains(op)) {
      reduceOps.push_back(cast<mlir::triton::ReduceOp>(op));
      continue;
    }
    if (isTileablePointwiseOp(op, extent, sliceEnc)) {
      bodyAndScanOps.push_back(op);
      bodyAndScanSet.insert(op);
      pureBodySet.insert(op);
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      if (!isSupportedTiledIfOp(ifOp, extent, sliceEnc))
        return false;
      bodyAndScanOps.push_back(op);
      bodyAndScanSet.insert(op);
      pureBodySet.insert(op);
      continue;
    }
    if (auto scan = dyn_cast<mlir::triton::ScanOp>(op)) {
      CombinerKind kind;
      Type scalarTy;
      if (scan.getReverse() || scan.getAxis() != 0 ||
          scan.getNumOperands() != 1 || scan.getNumResults() != 1 ||
          !is1DTensorOfExtent(scan.getOperand(0).getType(), extent, sliceEnc) ||
          !matchSimpleCombiner(scan.getCombineOp(), kind, scalarTy) ||
          (kind != CombinerKind::AddF && kind != CombinerKind::AddI))
        return false;
      scanOps.push_back(scan);
      scanSet.insert(op);
      bodyAndScanOps.push_back(op);
      bodyAndScanSet.insert(op);
      continue;
    }
    return false;
  }

  if (scanOps.empty() || reduceOps.empty())
    return false;

  // Enforce memory-ordering safety for ALL phase counts (`numPhases >= 1`):
  // emitting `hotFor` at `plan.anchorOp` moves slice loads down to the
  // terminal reduction, so no interleaved store or side-effecting op may sit
  // inside `[firstSliceIdx, lastSliceIdx]`.
  for (unsigned idx = firstSliceIdx; idx <= lastSliceIdx; ++idx) {
    Operation *op = blockOps[idx];
    if (tensorSet.contains(op) || reduceSet.contains(op) || cstSet.contains(op))
      continue;
    if (!isReadOnlyInterleavedScalarOp(op))
      return false;
  }

  // 4. Partition `reduceOps` into sequential monotonic phases.
  unsigned numReds = reduceOps.size();
  SmallVector<SmallVector<mlir::triton::ReduceOp, 4>, 4> phases;
  for (unsigned i = 0; i < numReds; ++i) {
    mlir::triton::ReduceOp candRed = reduceOps[i];
    unsigned candPos = opPos[candRed.getOperation()];
    bool canJoin = !phases.empty();
    if (canJoin) {
      for (mlir::triton::ReduceOp prevRed : phases.back()) {
        for (Operation *rawUser : prevRed->getUsers()) {
          Operation *topUser = ancestorInBlock(rawUser);
          if (!topUser || opPos[topUser] <= candPos) {
            canJoin = false;
            break;
          }
        }
        if (!canJoin)
          break;
      }
    }
    if (canJoin)
      phases.back().push_back(candRed);
    else
      phases.push_back({candRed});
  }
  unsigned numPhases = phases.size();

  struct PhasePlan {
    Operation *anchorOp;
    SmallVector<arith::ConstantOp> phaseCsts;
    SmallVector<Operation *> hotBodyAndScanOps;
    SmallVector<mlir::triton::ScanOp> phaseScanOps;
    SmallVector<mlir::triton::ReduceOp> hotReduceOps;
    SmallVector<ColdSinkInfo> coldSinks;
    std::optional<ZeroSkipIdiom> zeroSkip;
  };
  SmallVector<PhasePlan, 4> plans;
  llvm::SmallPtrSet<Operation *, 4> claimedSelects;

  auto canSafelySinkColdToSelect = [&](unsigned selPos) -> bool {
    for (unsigned idx = lastSliceIdx + 1; idx < selPos; ++idx) {
      Operation *between = blockOps[idx];
      if (claimedSelects.contains(between))
        continue;
      if (!isReadOnlyInterleavedScalarOp(between))
        return false;
    }
    return true;
  };

  for (unsigned p = 0; p < numPhases; ++p) {
    PhasePlan plan;
    plan.anchorOp = phases[p].back().getOperation();
    unsigned anchorPos = opPos[plan.anchorOp];

    for (mlir::triton::ReduceOp red : phases[p]) {
      for (Operation *rawUser : red->getUsers()) {
        Operation *topUser = ancestorInBlock(rawUser);
        if (!topUser || opPos[topUser] <= anchorPos)
          return false;
      }
    }

    if (p + 1 == numPhases) {
      for (mlir::triton::ReduceOp red : phases[p]) {
        Value redRes = red->getResult(0);
        if (red->hasOneUse()) {
          Operation *onlyUser = *red->getUsers().begin();
          if (auto sel = dyn_cast<arith::SelectOp>(onlyUser)) {
            unsigned selPos =
                sel->getBlock() == &block ? opPos[sel.getOperation()] : 0;
            if (sel->getBlock() == &block && selPos > lastSliceIdx &&
                !isa<ShapedType>(sel.getType()) &&
                !claimedSelects.contains(sel) && sel.getCondition() != redRes &&
                (sel.getTrueValue() == redRes) !=
                    (sel.getFalseValue() == redRes) &&
                canSafelySinkColdToSelect(selPos)) {
              SmallVector<Operation *> coldSlice = backwardSliceWithin(
                  {red.getOperand(0)}, bodyAndScanOps, bodyAndScanSet);
              bool usesScan = llvm::any_of(coldSlice, [&](Operation *op) {
                return scanSet.contains(op);
              });
              if (!usesScan) {
                claimedSelects.insert(sel.getOperation());
                plan.coldSinks.push_back(
                    ColdSinkInfo{red, sel, sel.getTrueValue() == redRes,
                                 std::move(coldSlice)});
                continue;
              }
            }
          }
        }
        plan.hotReduceOps.push_back(red);
      }
      if (plan.hotReduceOps.empty()) {
        plan.hotReduceOps.assign(phases[p].begin(), phases[p].end());
        plan.coldSinks.clear();
      }
    } else {
      plan.hotReduceOps.assign(phases[p].begin(), phases[p].end());
    }

    SmallVector<Value> hotSeeds;
    for (mlir::triton::ReduceOp red : plan.hotReduceOps)
      hotSeeds.push_back(red.getOperand(0));
    plan.hotBodyAndScanOps =
        backwardSliceWithin(hotSeeds, bodyAndScanOps, bodyAndScanSet);
    for (Operation *op : plan.hotBodyAndScanOps)
      if (auto sc = dyn_cast<mlir::triton::ScanOp>(op))
        plan.phaseScanOps.push_back(sc);

    auto checkOpDominatesAnchor = [&](Operation *sliceOp) -> bool {
      if (opPos[sliceOp] >= anchorPos)
        return false;
      auto checkVal = [&](Value v) -> bool {
        Operation *def = v.getDefiningOp();
        if (!def)
          return true;
        if (cstSet.contains(def))
          return true;
        if (def->getBlock() != &block) {
          if (!isa<ShapedType>(v.getType()) &&
              blockDominatesOrEquals(def->getBlock(), &block))
            return true;
          Operation *topDef = ancestorInBlock(def);
          return topDef && tensorSet.contains(topDef);
        }
        if (tensorSet.contains(def))
          return true;
        return opPos[def] < anchorPos;
      };
      for (Value v : sliceOp->getOperands())
        if (!checkVal(v))
          return false;
      if (auto ifOp = dyn_cast<scf::IfOp>(sliceOp)) {
        for (Block *arm : {ifOp.thenBlock(), ifOp.elseBlock()})
          for (Operation &inner : *arm)
            for (Value v : inner.getOperands())
              if (!checkVal(v))
                return false;
      }
      return true;
    };

    for (Operation *op : plan.hotBodyAndScanOps)
      if (!checkOpDominatesAnchor(op))
        return false;
    for (const ColdSinkInfo &cold : plan.coldSinks)
      for (Operation *op : cold.sliceOps)
        if (!checkOpDominatesAnchor(op))
          return false;

    llvm::SmallPtrSet<Operation *, 8> usedCsts;
    auto collectCstsFrom = [&](ArrayRef<Operation *> ops) {
      for (Operation *op : ops) {
        for (Value v : op->getOperands())
          if (Operation *d = v.getDefiningOp(); d && cstSet.contains(d))
            usedCsts.insert(d);
        if (auto ifOp = dyn_cast<scf::IfOp>(op))
          for (Block *arm : {ifOp.thenBlock(), ifOp.elseBlock()})
            for (Operation &inner : *arm)
              for (Value v : inner.getOperands())
                if (Operation *d = v.getDefiningOp(); d && cstSet.contains(d))
                  usedCsts.insert(d);
      }
    };
    collectCstsFrom(plan.hotBodyAndScanOps);
    for (const ColdSinkInfo &cold : plan.coldSinks)
      collectCstsFrom(cold.sliceOps);
    for (arith::ConstantOp cst : cstOps)
      if (usedCsts.contains(cst.getOperation()))
        plan.phaseCsts.push_back(cst);

    if (plan.phaseScanOps.size() == 1 && plan.hotReduceOps.size() == 1) {
      mlir::triton::ScanOp sOnly = plan.phaseScanOps.front();
      mlir::triton::ReduceOp rOnly = plan.hotReduceOps.front();
      if (auto cand =
              matchZeroSkipCountIdiom(sOnly, rOnly, rangeVal, pureBodySet)) {
        bool otherScanUsers =
            llvm::any_of(plan.hotBodyAndScanOps, [&](Operation *op) {
              if (op == sOnly.getOperation() || cand->postScanOps.contains(op))
                return false;
              return llvm::is_contained(op->getOperands(), sOnly->getResult(0));
            });
        if (!otherScanUsers)
          plan.zeroSkip = std::move(*cand);
      }
    }

    plans.push_back(std::move(plan));
  }

  if (dryRun)
    return true;

  for (PhasePlan &plan : plans) {
    emitStripMinedPhase(
        plan.anchorOp, rangeOp.getLoc(), extent, tileSize, sliceEnc, tileEnc,
        rangeVal, plan.phaseCsts, plan.hotBodyAndScanOps, plan.phaseScanOps,
        plan.hotReduceOps, plan.coldSinks, plan.zeroSkip, blockOps);
  }

  for (auto it = blockOps.rbegin(); it != blockOps.rend(); ++it)
    if (tensorSet.contains(*it) || reduceSet.contains(*it))
      (*it)->erase();
  for (arith::ConstantOp cst : cstOps)
    if (cst->use_empty())
      cst.erase();

  return true;
}

static bool optimizeFuncCollectivesInPlace(mlir::triton::FuncOp func,
                                           unsigned tileSize,
                                           unsigned minExtent,
                                           bool requireBlocked) {
  const int64_t tSize = static_cast<int64_t>(tileSize);
  const int64_t primaryMinExt = static_cast<int64_t>(minExtent);
  if (tSize < 32 || !llvm::isPowerOf2_64(tSize) || primaryMinExt <= tSize)
    return false;

  // Snapshot all basic blocks in `func` (including nested `scf.for` / `scf.if`
  // blocks created by `SIMTAutoBlockify`) before mutating IR so newly emitted
  // tile loops are never re-visited.
  SmallVector<Block *> candidateBlocks;
  func.walk([&](Block *blk) {
    if (Operation *parent = blk->getParentOp()) {
      if (isa<mlir::triton::ScanOp, mlir::triton::ReduceOp>(parent))
        return;
    }
    candidateBlocks.push_back(blk);
  });

  bool hasPrimarySlice = false;
  for (Block *blk : candidateBlocks) {
    for (Operation &op : *blk) {
      auto mr = dyn_cast<mlir::triton::MakeRangeOp>(&op);
      if (!mr || mr.getStart() != 0 || mr.getEnd() < primaryMinExt)
        continue;
      if (tryStripMineRange(*blk, mr, tSize, primaryMinExt, requireBlocked,
                            /*dryRun=*/true)) {
        hasPrimarySlice = true;
        break;
      }
    }
    if (hasPrimarySlice)
      break;
  }
  if (!hasPrimarySlice)
    return false;

  bool changed = false;
  const int64_t secondaryMinExt = std::min(primaryMinExt, tSize * 2);
  for (Block *blk : candidateBlocks) {
    // 1. Widen accompanying masked sub-warp 1D collective slices (2 <= P < 32).
    SmallVector<int64_t> subWarpExtents;
    for (Operation &op : *blk) {
      if (auto mr = dyn_cast<mlir::triton::MakeRangeOp>(&op)) {
        int64_t ext = mr.getEnd();
        if (mr.getStart() == 0 && ext >= 2 && ext < 32 &&
            !llvm::is_contained(subWarpExtents, ext))
          subWarpExtents.push_back(ext);
      }
    }
    llvm::sort(subWarpExtents);
    for (int64_t ext : subWarpExtents)
      changed |=
          tryWidenSubWarpExtent(*blk, ext, /*targetWidth=*/32, requireBlocked);

    // 2. Strip-mine all closed wide 1D scan+reduction slices (`> tileSize`) in
    //    this block so the entire single-warp body fits registers.
    llvm::SmallPtrSet<Operation *, 8> triedRanges;
    bool progress = true;
    while (progress) {
      progress = false;
      for (Operation &op : *blk) {
        auto mr = dyn_cast<mlir::triton::MakeRangeOp>(&op);
        if (!mr || mr.getStart() != 0 || mr.getEnd() < secondaryMinExt ||
            !triedRanges.insert(mr.getOperation()).second)
          continue;
        if (tryStripMineRange(*blk, mr, tSize, secondaryMinExt,
                              requireBlocked)) {
          changed = true;
          progress = true;
          break;
        }
      }
    }
  }
  return changed;
}

struct OptimizeSIMTCollectivesPass
    : public impl::OptimizeSIMTCollectivesBase<OptimizeSIMTCollectivesPass> {
  explicit OptimizeSIMTCollectivesPass(
      const OptimizeSIMTCollectivesOptions &options)
      : impl::OptimizeSIMTCollectivesBase<OptimizeSIMTCollectivesPass>(
            options) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool requireBlocked = false;
    if (Attribute nwAttr = module->getAttr("ttg.num-warps")) {
      auto nwInt = dyn_cast<IntegerAttr>(nwAttr);
      if (!nwInt || nwInt.getInt() != 1)
        return;
      int64_t tpw = 32;
      if (Attribute tpwAttr = module->getAttr("ttg.threads-per-warp")) {
        auto tpwInt = dyn_cast<IntegerAttr>(tpwAttr);
        if (!tpwInt)
          return;
        tpw = tpwInt.getInt();
      }
      if (tpw != 32)
        return;
      requireBlocked = true;
    }

    bool anyChanged = false;
    SmallVector<mlir::triton::FuncOp> funcs;
    module.walk([&](mlir::triton::FuncOp fn) { funcs.push_back(fn); });
    for (mlir::triton::FuncOp func : funcs)
      anyChanged |= optimizeFuncCollectivesInPlace(func, tileSize, minExtent,
                                                   requireBlocked);

    if (anyChanged && failed(mlir::verify(module)))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createOptimizeSIMTCollectivesPass(
    const OptimizeSIMTCollectivesOptions &options) {
  return std::make_unique<OptimizeSIMTCollectivesPass>(options);
}

} // namespace triton
} // namespace bishengir
