//===- AnalyzeVectorLayout.cpp ----------------------------------*- C++ -*-===//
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
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include <utility>
namespace mlir {
#define GEN_PASS_DEF_ANALYZEVECTORLAYOUT
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "analyze-vector-layout"
#define DBG(msg)                                                               \
  LLVM_DEBUG(llvm::dbgs() << "[" << __func__ << "]: "; msg;                    \
             llvm::dbgs() << "\n";)

using namespace mlir;

namespace {

using State = hivmave::VecMemType;
using FunctionType = hivmave::FunctionDistType;

/// Returns the number of bits one logical lane of \p elemBitWidth occupies in a
/// vector register when the value is laid out as \p state.
///
/// The packed layouts replicate a lane over 2 (B*_2VL) or 4 (B8_4VL) slots, so
/// their per-lane footprint doubles/quadruples. Dense layouts keep the natural
/// element width.
static unsigned getLayoutLaneBitWidth(State state, unsigned elemBitWidth) {
  switch (state) {
  case State::B8_2VL:
  case State::B16_2VL:
    return elemBitWidth * 2;
  case State::B8_4VL:
    return elemBitWidth * 4;
  default:
    return elemBitWidth;
  }
}

/// Returns the number of lanes one store instruction can move when the value is
/// laid out as \p state, i.e. how long a single write under that layout is.
///
/// A masked store is lowered to a single VSTS that consumes exactly one vector
/// register (see AVENormalizeOps::changeStoreVectorType), so it covers the
/// register capacity of the selected layout: dense layouts move one element per
/// lane, while the packed ones replicate a lane over 2 or 4 slots and therefore
/// cover fewer elements.
static int64_t getLayoutCoveredLanes(State state, unsigned elemBitWidth) {
  // A predicate lane is one bit of the predicate register, so its footprint
  // does not depend on the predication granularity the layout selects.
  if (elemBitWidth == 1)
    return static_cast<int64_t>(hivm::util::PREDICATE_BITS);

  // 64-bit lanes are served by two 32-bit passes (see elemBitwidthOf).
  if (elemBitWidth == 64)
    elemBitWidth = 32;

  return static_cast<int64_t>(hivm::util::VL_BITS /
                              getLayoutLaneBitWidth(state, elemBitWidth));
}

/// Returns the number of elements a masked store writes into its destination,
/// or std::nullopt when that cannot be bounded statically.
///
/// A store value is built for a whole vector register, so it can be wider than
/// the region actually stored: the padded tail is dead, because the mask only
/// selects the destination. The write is therefore bounded by the innermost
/// static dimension of the destination.
///
/// A dynamic destination extent is not bounded at all: an unknown extent cannot
/// prove a truncation, and rejecting every packed layout there would turn
/// otherwise valid IR into "No Solve".
static std::optional<int64_t>
getStoredElementCount(hivmave::VFMaskedStoreOp store) {
  auto vecType = dyn_cast<VectorType>(store.getVal().getType());
  if (!vecType || !vecType.hasStaticShape())
    return std::nullopt;

  ArrayRef<int64_t> shape = store.getMemRefType().getShape();
  if (shape.empty() || ShapedType::isDynamic(shape.back()))
    return std::nullopt;

  int64_t numElements = vecType.getNumElements();
  return shape.back() < numElements ? shape.back() : numElements;
}

/// Returns true when writing \p value under \p state covers the
/// \p storedElements lanes the destination needs.
static bool isLayoutWritableFor(Value value, State state,
                                int64_t storedElements) {
  auto vecType = dyn_cast<VectorType>(value.getType());
  if (!vecType || !vecType.hasStaticShape())
    return true;

  int64_t requiredLanes = vecType.getNumElements();
  if (storedElements < requiredLanes)
    requiredLanes = storedElements;
  return getLayoutCoveredLanes(state, vecType.getElementTypeBitWidth()) >=
         requiredLanes;
}

template <typename S1, typename S2> constexpr uint32_t COMB_CASE(S1 s1, S2 s2) {
  return (static_cast<uint32_t>(s1) << 8) | static_cast<uint32_t>(s2);
}

template <typename S1, typename S2, typename S3>
constexpr uint32_t COMB_CASE(S1 s1, S2 s2, S3 s3) {
  return (static_cast<uint32_t>(s1) << 16) | (static_cast<uint32_t>(s2) << 8) |
         static_cast<uint32_t>(s3);
}

template <typename S1, typename S2, typename S3, typename S4>
constexpr uint32_t COMB_CASE(S1 s1, S2 s2, S3 s3, S4 s4) {
  return (static_cast<uint32_t>(s1) << 24) | (static_cast<uint32_t>(s2) << 16) |
         (static_cast<uint32_t>(s3) << 8) << static_cast<uint32_t>(s4);
}

hivmave::FunctionDistTypeAttr createFunctionDistTypeAttr(MLIRContext *ctx,
                                                         FunctionType ftype) {
  return hivmave::FunctionDistTypeAttr::get(ctx, ftype);
}

hivmave::VectorLayoutAttr
createVecLayoutAttr(MLIRContext *ctx, hivmave::VecMemTypeAttr memTypeAttr) {
  return hivmave::VectorLayoutAttr::get(ctx, memTypeAttr);
}

hivmave::VectorLayoutAttr createVecLayoutAttr(MLIRContext *ctx,
                                              hivmave::VecMemType memType) {
  return createVecLayoutAttr(ctx, hivmave::VecMemTypeAttr::get(ctx, memType));
}

void setResultVecTypeAttr(Operation *op, RewriterBase &rewriter,
                          DenseMap<Value, State> &states) {
  rewriter.setInsertionPoint(op);
  DBG(llvm::dbgs() << "set op: " << op->getName(););
  SmallVector<Type> newResultTypes;
  bool hasVecRes = false;
  std::optional<State> fallbackState;
  for (auto res : op->getResults()) {
    if (auto vecType = dyn_cast<VectorType>(res.getType())) {
      if (states.contains(res)) {
        fallbackState = states[res];
        break;
      }
    }
  }
  for (auto res : op->getResults()) {
    if (auto vecType = dyn_cast<VectorType>(res.getType())) {
      hasVecRes = true;
      if (states.contains(res)) {
        auto attr = createVecLayoutAttr(op->getContext(), states[res]);
        DBG(llvm::dbgs() << "set result state: " << states[res];);
        newResultTypes.push_back(vecType.cloneWith(attr));
        continue;
      }
      if (fallbackState.has_value()) {
        auto attr = createVecLayoutAttr(op->getContext(), *fallbackState);
        DBG(llvm::dbgs() << "set result fallback state: " << *fallbackState;);
        newResultTypes.push_back(vecType.cloneWith(attr));
        continue;
      }
    }
    newResultTypes.push_back(res.getType());
  }
  if (!hasVecRes) {
    DBG(llvm::dbgs() << "Skip ucc";);
    return;
  }
  OperationState state(op->getLoc(), op->getName());
  state.addOperands(op->getOperands());
  state.addAttributes(op->getAttrs());
  state.addTypes(newResultTypes);

  auto replacer = rewriter.create(state);
  rewriter.replaceOp(op, replacer);
}

void setForOpLayoutAttr(scf::ForOp forOp, IRRewriter &rewriter) {
  Block *oldLoopBody = forOp.getBody();
  rewriter.setInsertionPointAfter(forOp);

  auto newForOp = rewriter.create<scf::ForOp>(
      forOp.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
      forOp.getStep(), forOp.getInitArgs());
  auto &body = newForOp.getBody()->getOperations();
  if (!body.empty())
    newForOp.getBody()->getOperations().pop_back();
  newForOp->setAttrs(forOp->getAttrs());
  Block *loopBody = newForOp.getBody();
  rewriter.setInsertionPointToStart(loopBody);
  SmallVector<Value> iterArgs;
  iterArgs.push_back(newForOp.getInductionVar());
  for (auto [initArg, iterArg] :
       llvm::zip(newForOp.getInitArgs(), newForOp.getRegionIterArgs())) {
    iterArgs.push_back(iterArg);
  }
  rewriter.mergeBlocks(oldLoopBody, loopBody, iterArgs);
  SmallVector<Value> replacements;
  for (auto [opResult, newOpResult] :
       llvm::zip(forOp->getResults(), newForOp.getResults())) {
    replacements.push_back(newOpResult);
  }
  rewriter.replaceOp(forOp, replacements);
}

void legalizeCallOp(func::CallOp callOp, IRRewriter &rewriter) {
  rewriter.setInsertionPoint(callOp);
  SmallVector<Value> newOperands;
  for (auto operand : callOp->getOperands()) {
    if (auto vecType = dyn_cast<VectorType>(operand.getType())) {
      auto newOperand = rewriter.create<hivmave::VectorLayoutCastOp>(
          callOp->getLoc(), vecType.cloneWith({}), operand);
      newOperands.push_back(newOperand);
    } else {
      newOperands.push_back(operand);
    }
  }
  auto newCallOp = rewriter.replaceOpWithNewOp<func::CallOp>(
      callOp, callOp.getCallee(), callOp->getResultTypes(), newOperands);

  // copy custom attribtues
  for (auto attr : callOp->getAttrs()) {
    if (attr.getName() != "callee") {
      newCallOp->setAttr(attr.getName(), attr.getValue());
    }
  }

  rewriter.setInsertionPointAfter(newCallOp);
  for (auto res : newCallOp->getResults()) {
    if (auto vecType = dyn_cast<VectorType>(res.getType())) {
      State s;
      switch (vecType.getElementTypeBitWidth()) {
      case 1:
      case 8:
        s = State::B8;
        break;
      case 16:
        s = State::B16;
        break;
      case 32:
        s = State::B32;
        break;
      default:
        llvm::report_fatal_error("unsupported vector element bit width");
      }
      auto newRes = rewriter.create<hivmave::VectorLayoutCastOp>(
          newCallOp.getLoc(),
          vecType.cloneWith(createVecLayoutAttr(newCallOp->getContext(), s)),
          res);
      rewriter.replaceUsesWithIf(res, newRes, [&](OpOperand &use) {
        return use.getOwner() != newRes;
      });
    }
  }
}

auto getFunctionTypeAttr(IRRewriter &rewriter, FunctionType ftype) {
  return createFunctionDistTypeAttr(rewriter.getContext(), ftype);
}

bool setFunctionAttr(IRRewriter &rewriter, Operation *op, FunctionType ftype) {
  if (ftype == FunctionType::INVALID) {
    return false;
  }
  // There is no need to set op to NONE attribute.
  if (ftype != FunctionType::NONE)
    op->setAttr("functionType", getFunctionTypeAttr(rewriter, ftype));
  return true;
}

struct TreeSolve;
using TreeSolvePtr = std::shared_ptr<TreeSolve>;
using TreeSolves = std::vector<TreeSolvePtr>;

struct SolveStep;
using SolveStepPtr = std::shared_ptr<SolveStep>;

struct SolveStep {
  SolveStepPtr subSolveStep;
  Operation *problem;
  FunctionType problemSolve;

  SolveStep(SolveStepPtr sub, Operation *prob, FunctionType probS)
      : subSolveStep(sub), problem(prob), problemSolve(probS) {}
};

struct TreeSolve : public std::enable_shared_from_this<TreeSolve> {
  DenseMap<Value, State> inputs;
  SolveStepPtr solveStep;
  Operation *problem;

  TreeSolve() : inputs({}), solveStep(nullptr), problem(nullptr) {}
  TreeSolve(DenseMap<Value, State> ins, SolveStepPtr step)
      : inputs(std::move(ins)), solveStep(std::move(step)), problem(nullptr) {}

  SmallVector<Value> getVectorOperand(Operation *op) {
    SmallVector<Value> res;
    for (auto operand : op->getOperands()) {
      if (isa<VectorType>(operand.getType())) {
        res.push_back(operand);
      }
    }
    return res;
  }

  SmallVector<Value> getVectorResults(Operation *op) {
    SmallVector<Value> results;
    for (auto res : op->getResults()) {
      if (isa<VectorType>(res.getType())) {
        results.push_back(res);
      }
    }
    return results;
  }

  int elemBitwidthOf(Value vector) {
    // assume value is vector type
    auto vecType = dyn_cast<VectorType>(vector.getType());
    auto res = vecType.getElementTypeBitWidth();
    return res == 64 ? 32 : static_cast<int>(res);
  }

  State defaultStateForBitwidth(int bitwidth) {
    switch (bitwidth) {
    case 1:
    case 8:
      return State::B8;
    case 16:
      return State::B16;
    case 32:
      return State::B32;
    default:
      assert(0 && "unsupported bitwidth for default state");
      return State::B8;
    }
  }

  State getState(Value v) {
    assert(inputs.contains(v) && "no state for value");
    return inputs[v];
  }

  TreeSolvePtr wrapThis(FunctionType probS,
                        SmallVector<std::pair<Value, State>> newIns) {
    DBG(
        if (problem->getNumResults() > 0) {
          auto res = problem->getResult(0);
          llvm::dbgs() << "====Find solve: " << probS << " -> "
                       << getState(res);
        } else { llvm::dbgs() << "====Find solve: " << probS; });
    DBG(llvm::dbgs() << "========Inputs: [\n";
        for (auto [v, sv]
             : newIns) llvm::dbgs()
        << "========\t" << sv << "->" << v << "\n";
        llvm::dbgs() << "]";);
    DenseMap<Value, State> ins;
    ins.copyFrom(inputs);
    for (auto newIn : newIns) {
      if (ins.contains(newIn.first) && ins[newIn.first] != newIn.second) {
        DBG(llvm::dbgs() << "========State Conflict: " << newIn.first << "["
                         << ins[newIn.first] << " <=> " << newIn.second
                         << "]";);
        return nullptr;
      }
      ins.insert(newIn);
    }
    auto newStep = std::make_shared<SolveStep>(solveStep, problem, probS);
    return std::make_shared<TreeSolve>(std::move(ins), newStep);
  }

  TreeSolvePtr wrapThis(FunctionType probS,
                        SmallVector<std::pair<Value, State>> baseIns,
                        SmallVector<std::pair<Value, State>> diffIns) {
    SmallVector<std::pair<Value, State>> newIns(baseIns.begin(), baseIns.end());
    for (auto in : diffIns)
      newIns.push_back(in);
    return wrapThis(probS, newIns);
  }

  TreeSolves normalizeTreeSolves(TreeSolves solves) {
    TreeSolves res;
    for (auto solve : solves) {
      if (solve != nullptr)
        res.push_back(solve);
    }
    return res;
  }

  TreeSolves solveProblem(Operation *op) {
    assert(problem == nullptr);
    problem = op;
    TreeSolves solves =
        TypeSwitch<Operation *, TreeSolves>(problem)
            .Case<hivmave::VFPgeOp>(
                [&](auto op) { return solvePregGenProblem(op); })
            .Case<hivmave::VFBroadcastScalarMaskOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFLoadOp>([&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFMaskedStoreOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<UnrealizedConversionCastOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::VectorLayoutCastOp>(
                [&](auto op) { return solveVectorLayoutCastProblem(op); })
            .Case<scf::ForOp>([&](auto op) { return solveProblem(op); })
            .Case<scf::YieldOp>([&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFBroadcastScalarOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFPregTypeCastOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::PregPackOp>(
                [&](auto op) { return inferPregPackLayout(op); })
            .Case<hivmave::PregUnpackOp>(
                [&](auto op) { return inferPregUnpackLayout(op); })
            .Case<hivmave::PregInterleaveOp>(
                [&](auto op) { return inferPregInterleaveLayout(op); })
            .Case<hivmave::PregDeinterleaveOp>(
                [&](auto op) { return inferPregInterleaveLayout(op); })
            .Case<hivmave::VFRegisterGatherOp>(
                [&](auto op) { return inferRegisterGatherLayout(op); })
            .Case<hivmave::VFBlockGatherOp>([&](auto op) {
              if (getState(op.getRes()) != State::B32)
                return TreeSolves{};
              return TreeSolves{
                  wrapThis(FunctionType::NONE, {{op.getIndexVec(), State::B32},
                                                {op.getMask(), State::B32}})};
            })
            .Case<hivmave::GroupReductionOp>(
                [&](auto op) { return inferGroupReductionLayout(op); })
            .Case<hivmave::VFPltOp>(
                [&](auto op) { return solvePregGenProblem(op); })
            .Case<hivmave::VFSelectOp, hivmave::VFSelectRv2Op,
                  hivmave::VFAddsOp, hivmave::VFExpOp, hivmave::VFMulsOp,
                  hivmave::PregXorOp, hivmave::PregOrOp, hivmave::PregAndOp,
                  hivmave::PregNotOp, hivmave::VFMulOp, hivmave::VFAddOp,
                  hivmave::VFSubOp, hivmave::VFDivOp,
                  hivmave::VFBroadcastVectorOp, hivmave::VFXorOp,
                  hivmave::VFAndOp, hivmave::VFOrOp, hivmave::ReductionOp,
                  hivmave::VFModOp, hivmave::VFModUIOp, hivmave::VFExpOp,
                  hivmave::VFShlOp, hivmave::VFShrOp, hivmave::VFShrsOp,
                  hivmave::VFShlsOp, hivmave::VFMinOp, hivmave::VFMaxOp,
                  hivmave::VFMinsOp, hivmave::VFMaxsOp, hivmave::VMinSIOp,
                  hivmave::VMaxSIOp, hivmave::VFAbsOp, hivmave::VFNegOp,
                  hivmave::VFNotOp, hivmave::VFSqrtOp, hivmave::VFRsqrtOp,
                  hivmave::VFLnOp, hivmave::VFReluOp, hivmave::VFDivfOp,
                  hivmave::VFDivFHPOp, hivmave::VFAbsDiffOp, hivmave::VFSaddOp,
                  hivmave::VFSsubOp, hivmave::VFRndOp, hivmave::VFPReluOp,
                  hivmave::VFExpdifOp, hivmave::VFVMULLOp, hivmave::VFMulaOp,
                  hivmave::VMaxUIOp, hivmave::VMinUIOp, hivmave::VFLRelusOp,
                  hivmave::VMaxsSIOp, hivmave::VMinsSIOp, hivmave::VMaxsUIOp,
                  hivmave::VMinsUIOp, hivmave::VFCmpS, hivmave::VFVtrcOp,
                  hivmave::VFmaOp, hivmave::VFmsOp, hivmave::VFnmaOp,
                  hivmave::VFnmsOp, hivmave::VMaddOp, hivmave::VMsubOp,
                  hivmave::VNmaddOp, hivmave::VNmsubOp>(
                [&](auto op) { return solveMaskProblem(op); })
            .Case<hivmave::VFCmpOp>([&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFScatterOp>(
                [&](hivmave::VFScatterOp scatter) -> TreeSolves {
                  unsigned bits = cast<VectorType>(scatter.getVal().getType())
                                      .getElementTypeBitWidth();
                  if ((bits != 16 && bits != 32) ||
                      (bits == 16 && !hacc::utils::isAscend960(
                                         scatter->getParentOfType<ModuleOp>())))
                    return solveProblemDefault(scatter);
                  State state = defaultStateForBitwidth(bits);
                  return {wrapThis(FunctionType::NORM,
                                   {{scatter.getVal(), state},
                                    {scatter.getIndexVec(), state},
                                    {scatter.getMask(), state}})};
                })
            .Case<hivmave::VFStoreWithStrideOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFTruncFOp, hivmave::VFTruncIOp>(
                [&](auto op) { return solveTruncProblem(op); })
            .Case<hivmave::VFExtFOp, hivmave::VFExtUIOp, hivmave::VFExtSIOp>(
                [&](auto op) { return solveExtProblem(op); })
            .Case<hivmave::VFFpToUIntOp, hivmave::VFSIntToFpOp,
                  hivmave::VFUIntToFpOp, hivmave::VFFpToSIntOp>(
                [&](auto op) { return solveTypeConvertProblem(op); })
            .Case<func::CallOp>([&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFDHistV2Op, hivmave::VFCHistV2Op>(
                [&](auto op) { return solveHistV2Problem(op); })
            .Case<hivmave::VFGatherOp>(
                [&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFVpackOp>([&](auto op) { return solveProblem(op); })
            .Case<hivmave::VFDeInterleaveOp, hivmave::VFInterleaveOp>(
                [&](auto op) { return solveLayoutChangeProblem(op); })
            .Case<hivmave::VFVCIOp>([&](auto op) { return solveProblem(op); })
            // Any op that falls through to Default is not an explicitly handled
            // operation in the TypeSwitch. It could be a non-HIVMAVE dialect op
            // (e.g. arith.addi), a HIVMAVE op not yet registered here, or a
            // standard vector dialect op (e.g. vector.bitcast).
            .Default([&](Operation *op) { return solveProblemDefault(op); });
    return normalizeTreeSolves(solves);
  }

  TreeSolves solveProblem(hivmave::VFMaskedStoreOp op) {
    auto vector = op.getVal();
    auto mask = op.getMask();
    int elemBitwidth = elemBitwidthOf(vector);
    switch (elemBitwidth) {
    case 1:
      return {
          wrapThis(FunctionType::PB8, {{vector, State::B8}, {mask, State::B8}}),
          wrapThis(FunctionType::PB16,
                   {{vector, State::B16}, {mask, State::B16}}),
          wrapThis(FunctionType::PB32,
                   {{vector, State::B32}, {mask, State::B32}})};
    case 8:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B8}, {mask, State::B8}}),
              wrapThis(FunctionType::PK,
                       {{vector, State::B8_2VL}, {mask, State::B16}}),
              wrapThis(FunctionType::PK4,
                       {{vector, State::B8_4VL}, {mask, State::B32}})};
    case 16:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B16}, {mask, State::B16}}),
              wrapThis(FunctionType::PK,
                       {{vector, State::B16_2VL}, {mask, State::B32}})};
    case 32:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B32}, {mask, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFStoreWithStrideOp op) {
    auto vector = op.getVal();
    auto mask = op.getMask();
    auto vecType = op.getVectorType();
    auto elemBitwidth = vecType.getElementTypeBitWidth();
    switch (elemBitwidth) {
    case 8:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B8}, {mask, State::B8}}),
              wrapThis(FunctionType::DINTLV2,
                       {{vector, State::B8_2VL}, {mask, State::B8}}),
              wrapThis(FunctionType::DINTLV4,
                       {{vector, State::B8_4VL}, {mask, State::B8}})};
    case 16:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B16}, {mask, State::B16}}),
              wrapThis(FunctionType::DINTLV2,
                       {{vector, State::B16_2VL}, {mask, State::B16}})};
    case 32:
      return {wrapThis(FunctionType::NORM,
                       {{vector, State::B32}, {mask, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(UnrealizedConversionCastOp op) {
    // su == sv and treat all value as vector value
    // if src or res is vector value
    auto src = op->getOperand(0);
    auto res = op->getResult(0);
    return {wrapThis(FunctionType::NONE, {{src, getState(res)}})};
  }

  template <typename PregGenOp> TreeSolves solvePregGenProblem(PregGenOp op) {
    auto res = op.getRes();
    switch (getState(res)) {
    case State::B8:
      return {wrapThis(FunctionType::PB8, {})};
    case State::B16:
      return {wrapThis(FunctionType::PB16, {})};
    case State::B32:
      return {wrapThis(FunctionType::PB32, {})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFBroadcastScalarMaskOp op) {
    auto mask = op.getMask();
    auto res = op.getRes();
    switch (COMB_CASE(elemBitwidthOf(res), getState(res))) {
    case COMB_CASE(8, State::B8):
      return {wrapThis(FunctionType::NONE, {{mask, State::B8}})};
    case COMB_CASE(8, State::B8_2VL):
      return {wrapThis(FunctionType::NONE, {{mask, State::B16}})};
    case COMB_CASE(8, State::B8_4VL):
      return {wrapThis(FunctionType::NONE, {{mask, State::B32}})};
    case COMB_CASE(16, State::B16):
      return {wrapThis(FunctionType::NONE, {{mask, State::B16}})};
    case COMB_CASE(16, State::B16_2VL):
      return {wrapThis(FunctionType::NONE, {{mask, State::B32}})};
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::NONE, {{mask, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFLoadOp op) {
    auto res = op.getRes();
    switch (COMB_CASE(elemBitwidthOf(res), getState(res))) {
    case COMB_CASE(1, State::B8): // preg load
      return {wrapThis(FunctionType::PB8, {})};
    case COMB_CASE(1, State::B16): // preg load, unpack by intlv
      return {wrapThis(FunctionType::PB16, {})};
    case COMB_CASE(1, State::B32): // preg load, unpack by intlv
      return {wrapThis(FunctionType::PB32, {})};
    case COMB_CASE(8, State::B8):
      return {wrapThis(FunctionType::NORM, {})};
    case COMB_CASE(8, State::B8_2VL):
      return {wrapThis(FunctionType::PK, {})};
    case COMB_CASE(8, State::B8_4VL):
      return {wrapThis(FunctionType::PK4, {})};
    case COMB_CASE(16, State::B16):
      return {wrapThis(FunctionType::NORM, {})};
    case COMB_CASE(16, State::B16_2VL):
      return {wrapThis(FunctionType::PK, {})};
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::NORM, {})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(scf::ForOp forOp) {
    SmallVector<std::pair<Value, State>> newIns;
    for (auto [iterArg, res] :
         llvm::zip(forOp.getRegionIterArgs(), forOp->getResults())) {
      if (inputs.contains(iterArg) && inputs.contains(res)) {
        if (getState(iterArg) != getState(res))
          return {};
      }
    }
    for (auto [initArg, iterArg, res] :
         llvm::zip(forOp.getInitArgs(), forOp.getRegionIterArgs(),
                   forOp->getResults())) {
      if (!isa<VectorType>(iterArg.getType()))
        continue;
      if (inputs.contains(iterArg)) {
        newIns.push_back({initArg, getState(iterArg)});
      } else if (inputs.contains(res)) {
        newIns.push_back({initArg, getState(res)});
      } else {
        newIns.push_back({initArg, getState(iterArg)});
      }
    }

    return {wrapThis(FunctionType::NONE, newIns)};
  }

  TreeSolves solveProblem(scf::YieldOp yieldOp) {
    SmallVector<std::pair<Value, State>> newIns;
    auto forOp = yieldOp->getParentOfType<scf::ForOp>();
    for (auto [res, operand] :
         llvm::zip(forOp->getResults(), yieldOp->getOperands())) {
      if (isa<VectorType>(res.getType())) {
        newIns.push_back({operand, getState(res)});
      }
    }
    return {wrapThis(FunctionType::NONE, newIns)};
  }

  TreeSolves solveProblem(hivmave::VFBroadcastScalarOp brs) {
    auto res = brs.getRes();
    switch (COMB_CASE(elemBitwidthOf(res), getState(res))) {
    case COMB_CASE(1, State::B8):
    case COMB_CASE(1, State::B16):
    case COMB_CASE(1, State::B32):
    case COMB_CASE(8, State::B8):
    case COMB_CASE(8, State::B8_2VL):
    case COMB_CASE(8, State::B8_4VL):
    case COMB_CASE(16, State::B16):
    case COMB_CASE(16, State::B16_2VL):
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::NONE, {})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFPregTypeCastOp cast) {
    auto src = cast.getSrc();
    auto res = cast.getRes();
    State resState = getState(res);

    // Match the cast mode with the result layout and propagate the source
    // layout across this physical predicate-format conversion.
    switch (COMB_CASE(cast.getPregCastMode(), resState)) {
    case COMB_CASE(hivmave::PregCastMode::PK4_B32, State::B8):
      return {wrapThis(FunctionType::NONE, {{src, State::B32}})};
    case COMB_CASE(hivmave::PregCastMode::PK_B16, State::B8):
      return {wrapThis(FunctionType::NONE, {{src, State::B16}})};
    case COMB_CASE(hivmave::PregCastMode::UNPK4_B8, State::B32):
      return {wrapThis(FunctionType::NONE, {{src, State::B8}})};
    case COMB_CASE(hivmave::PregCastMode::UNPK_B8, State::B16):
      return {wrapThis(FunctionType::NONE, {{src, State::B8}})};
    case COMB_CASE(hivmave::PregCastMode::UNPK_B16, State::B32):
      return {wrapThis(FunctionType::NONE, {{src, State::B16}})};
    case COMB_CASE(hivmave::PregCastMode::PK_B32, State::B16):
      return {wrapThis(FunctionType::NONE, {{src, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves inferPregPackLayout(hivmave::PregPackOp op) {
    auto src = op.getSrc();
    auto srcType = cast<VectorType>(src.getType());
    switch (COMB_CASE(srcType.getNumElements(), getState(op.getRes()))) {
    case COMB_CASE(64, State::B16):
      return {wrapThis(FunctionType::NONE, {{src, State::B32}})};
    case COMB_CASE(128, State::B8):
      return {wrapThis(FunctionType::NONE, {{src, State::B16}})};
    default:
      return {};
    }
  }

  TreeSolves inferPregUnpackLayout(hivmave::PregUnpackOp op) {
    auto src = op.getSrc();
    auto srcType = cast<VectorType>(src.getType());
    switch (COMB_CASE(srcType.getNumElements(), getState(op.getRes()))) {
    case COMB_CASE(128, State::B32):
      return {wrapThis(FunctionType::NONE, {{src, State::B16}})};
    case COMB_CASE(256, State::B16):
      return {wrapThis(FunctionType::NONE, {{src, State::B8}})};
    default:
      return {};
    }
  }

  template <typename OpTy> TreeSolves inferPregInterleaveLayout(OpTy op) {
    auto src0 = op.getSrc0();
    auto src1 = op.getSrc1();
    auto srcType = cast<VectorType>(src0.getType());
    if (getState(op.getRes0()) != getState(op.getRes1()))
      return {};
    switch (COMB_CASE(srcType.getNumElements(), getState(op.getRes0()))) {
    case COMB_CASE(64, State::B32):
      return {wrapThis(FunctionType::NONE,
                       {{src0, State::B32}, {src1, State::B32}})};
    case COMB_CASE(128, State::B16):
      return {wrapThis(FunctionType::NONE,
                       {{src0, State::B16}, {src1, State::B16}})};
    case COMB_CASE(256, State::B8):
      return {
          wrapThis(FunctionType::NONE, {{src0, State::B8}, {src1, State::B8}})};
    default:
      return {};
    }
  }

  TreeSolves inferRegisterGatherLayout(hivmave::VFRegisterGatherOp op) {
    State natural = elemBitwidthOf(op.getSrc()) == 8    ? State::B8
                    : elemBitwidthOf(op.getSrc()) == 16 ? State::B16
                                                        : State::B32;
    if (getState(op.getRes()) != natural)
      return {};
    return {wrapThis(FunctionType::NONE, {{op.getSrc(), natural},
                                          {op.getIndex(), natural},
                                          {op.getMask(), natural}})};
  }

  TreeSolves inferGroupReductionLayout(hivmave::GroupReductionOp op) {
    State srcState =
        elemBitwidthOf(op.getSrc()) == 16 ? State::B16 : State::B32;
    State resState =
        elemBitwidthOf(op.getRes()) == 16 ? State::B16 : State::B32;
    if (getState(op.getRes()) != resState)
      return {};
    return {wrapThis(FunctionType::NONE, {{op.getSrc(), srcState}},
                     {{op.getMask(), srcState}})};
  }

  template <typename MaskOp> TreeSolves solveMaskProblem(MaskOp op) {
    auto res = op->getResult(0);
    auto mask = op.getMask();
    SmallVector<std::pair<Value, State>> newIns;
    for (auto operand : getVectorOperand(op)) {
      if (mask != operand) {
        switch (COMB_CASE(elemBitwidthOf(operand), getState(res))) {
        case COMB_CASE(1, State::B8):
        case COMB_CASE(1, State::B16):
        case COMB_CASE(1, State::B32):
        case COMB_CASE(8, State::B8):
        case COMB_CASE(8, State::B8_2VL):
        case COMB_CASE(8, State::B8_4VL):
        case COMB_CASE(16, State::B16):
        case COMB_CASE(16, State::B16_2VL):
        case COMB_CASE(32, State::B32):
          newIns.push_back({operand, getState(res)});
          break;
        default:
          return {};
        }
      }
    }
    switch (getState(res)) {
    case State::B8:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B8}})};
    case State::B8_2VL:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B16}})};
    case State::B8_4VL:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B32}})};
    case State::B16:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B16}})};
    case State::B16_2VL:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B32}})};
    case State::B32:
      return {wrapThis(FunctionType::NONE, newIns, {{mask, State::B32}})};
    default:
      return {};
    };
  }

  // The difference between vcmp and other mask op is
  // that the result of vcmp is vector of i1. other
  // mask ops are vectors of the same type of operands.
  // more precisly is that the result of vcmp is a mask,
  // others not.
  TreeSolves solveProblem(hivmave::VFCmpOp op) {
    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    auto mask = op.getMask();
    auto res = op.getRes();
    switch (COMB_CASE(elemBitwidthOf(lhs), getState(res))) {
    case COMB_CASE(32, State::B32):
      return {
          wrapThis(FunctionType::NONE,
                   {{lhs, State::B32}, {rhs, State::B32}, {mask, State::B32}})};
    case COMB_CASE(16, State::B32):
      return {wrapThis(
          FunctionType::NONE,
          {{lhs, State::B16_2VL}, {rhs, State::B16_2VL}, {mask, State::B32}})};
    case COMB_CASE(8, State::B32):
      return {wrapThis(
          FunctionType::NONE,
          {{lhs, State::B8_4VL}, {rhs, State::B8_4VL}, {mask, State::B32}})};
    case COMB_CASE(16, State::B16):
      return {
          wrapThis(FunctionType::NONE,
                   {{lhs, State::B16}, {rhs, State::B16}, {mask, State::B16}})};
    case COMB_CASE(8, State::B16):
      return {wrapThis(
          FunctionType::NONE,
          {{lhs, State::B8_2VL}, {rhs, State::B8_2VL}, {mask, State::B16}})};
    case COMB_CASE(8, State::B8):
      return {
          wrapThis(FunctionType::NONE,
                   {{lhs, State::B8}, {rhs, State::B8}, {mask, State::B8}})};
    default:
      return {};
    }
  }

  template <typename TruncOp> TreeSolves solveTruncProblem(TruncOp op) {
    auto src = op.getSrc();
    auto mask = op.getMask();
    auto res = op.getRes();
    auto srcElemWidth = elemBitwidthOf(src);
    // Special optimization in ave-process-vsstb(trunc[even] + trunc[odd] + vor)
    if (op->getAttr(hivmave::Layout_ChangeAttr::getMnemonic())) {
      switch (getState(res)) {
      case State::B16:
        return {wrapThis(FunctionType::C2C,
                         {{src, State::B32}, {mask, State::B32}})};
      case State::B8:
        return {wrapThis(FunctionType::C2C,
                         {{src, State::B16}, {mask, State::B16}})};
      default:
        return {};
      }
    }
    switch (COMB_CASE(srcElemWidth, getState(res))) {
    case COMB_CASE(32, State::B32): // i64 case
    case COMB_CASE(32, State::B16_2VL):
    case COMB_CASE(32, State::B8_4VL):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B32}, {mask, State::B32}})};
    case COMB_CASE(16, State::B8_2VL):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B16}, {mask, State::B16}})};
    case COMB_CASE(16, State::B8_4VL):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B16_2VL}, {mask, State::B32}})};
    default:
      return {};
    }
  }

  template <typename ExtOp> TreeSolves solveExtProblem(ExtOp op) {
    auto src = op.getSrc();
    auto mask = op.getMask();
    auto res = op.getRes();
    auto srcElemWidth = elemBitwidthOf(src);
    switch (COMB_CASE(srcElemWidth, getState(res))) {
    case COMB_CASE(8, State::B16):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B8_2VL}, {mask, State::B16}})};
    case COMB_CASE(8, State::B16_2VL):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B8_4VL}, {mask, State::B32}})};
    case COMB_CASE(8, State::B32):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B8_4VL}, {mask, State::B32}})};
    case COMB_CASE(16, State::B32):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B16_2VL}, {mask, State::B32}})};
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::EVEN,
                       {{src, State::B32}, {mask, State::B32}})};
    default:
      return {};
    }
  }

  template <typename TypeConvertOp>
  TreeSolves solveTypeConvertProblem(TypeConvertOp op) {
    auto src = op.getSrc();
    auto res = op.getRes();
    int srcElemBitwidth = elemBitwidthOf(src);
    int resElemBitwidth = elemBitwidthOf(res);
    if (srcElemBitwidth > resElemBitwidth)
      return solveTruncProblem(op);
    else if (srcElemBitwidth < resElemBitwidth)
      return solveExtProblem(op);
    else
      return solveMaskProblem(op);
  }

  TreeSolves solveProblem(func::CallOp op) {
    if (llvm::any_of(op->getResultTypes(),
                     [](Type tp) { return isa<VectorType>(tp); })) {
      return solveProblemDefault(op);
    }
    // All possible combinations of vector operands.
    std::vector<SmallVector<std::pair<Value, State>>> allInsCombine;
    for (auto vector : getVectorOperand(op)) {
      SmallVector<std::pair<Value, State>> tmpIns;
      switch (elemBitwidthOf(vector)) {
      case 1: {
        tmpIns.push_back({vector, State::B8});
        tmpIns.push_back({vector, State::B16});
        tmpIns.push_back({vector, State::B32});
      }; break;
      case 8: {
        tmpIns.push_back({vector, State::B8});
        tmpIns.push_back({vector, State::B8_2VL});
        tmpIns.push_back({vector, State::B8_4VL});
      }; break;
      case 16: {
        tmpIns.push_back({vector, State::B16});
        tmpIns.push_back({vector, State::B16_2VL});
      }; break;
      case 32:
        tmpIns.push_back({vector, State::B32});
        break;
      default:
        break;
      }
      if (allInsCombine.empty()) {
        for (auto tmpIn : tmpIns) {
          allInsCombine.push_back({tmpIn});
        }
      } else {
        std::vector<SmallVector<std::pair<Value, State>>> newAllInsCombine;
        for (auto tmpIn : tmpIns) {
          for (auto insCombine : allInsCombine) {
            SmallVector<std::pair<Value, State>> newInsCombine(
                insCombine.begin(), insCombine.end());
            newInsCombine.push_back(tmpIn);
            newAllInsCombine.push_back(newInsCombine);
          }
        }
        allInsCombine = newAllInsCombine;
      }
    }
    TreeSolves solves;
    for (auto insCombine : allInsCombine) {
      solves.push_back(wrapThis(FunctionType::NONE, insCombine));
    }
    return solves;
  }

  template <typename HistOp> TreeSolves solveHistV2Problem(HistOp op) {
    if (getState(op.getRes()) != State::B16)
      return {};
    return {wrapThis(FunctionType::NONE, {{op.getAcc(), State::B16},
                                          {op.getSrc(), State::B8},
                                          {op.getMask(), State::B8}})};
  }

  TreeSolves solveProblem(hivmave::VFGatherOp op) {
    auto index = op.getIndexVec();
    auto mask = op.getMask();
    auto res = op.getRes();
    SmallVector<std::pair<Value, State>> newIns;
    switch (COMB_CASE(elemBitwidthOf(index), getState(res))) {
    case COMB_CASE(16, State::B8_2VL):
      return {wrapThis(FunctionType::NONE,
                       {{mask, State::B8}, {index, State::B16}}),
              wrapThis(FunctionType::NONE,
                       {{mask, State::B16}, {index, State::B16}})};
    case COMB_CASE(16, State::B16):
      // A split B8 gather uses one logical predicate per 16-bit result slot.
      // Encode these 128-lane predicates at B16 granularity.
      if (op.getMemRefType().getElementTypeBitWidth() == 8 &&
          cast<VectorType>(mask.getType()).getNumElements() != 128)
        return {wrapThis(FunctionType::NONE,
                         {{mask, State::B16}, {index, State::B16}}),
                wrapThis(FunctionType::NONE,
                         {{mask, State::B8}, {index, State::B16}})};
      return {wrapThis(FunctionType::NONE,
                       {{mask, State::B16}, {index, State::B16}})};
    case COMB_CASE(16, State::B16_2VL):
    case COMB_CASE(16, State::B8_4VL):
      return {wrapThis(FunctionType::INTLV2,
                       {{mask, State::B16}, {index, State::B16}}),
              wrapThis(FunctionType::NONE,
                       {{mask, State::B32}, {index, State::B16_2VL}})};
    case COMB_CASE(32, State::B16_2VL):
      return {wrapThis(FunctionType::NONE,
                       {{mask, State::B32}, {index, State::B32}})};
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::NONE,
                       {{mask, State::B32}, {index, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFVpackOp op) {
    auto src = op.getSrc();
    auto res = op.getRes();
    switch (COMB_CASE(elemBitwidthOf(src), getState(res))) {
    case COMB_CASE(16, State::B8):
      return {wrapThis(FunctionType::NONE, {{src, State::B16}})};
    case COMB_CASE(32, State::B16):
      return {wrapThis(FunctionType::NONE, {{src, State::B32}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblem(hivmave::VFVCIOp op) {
    auto res = op.getRes();
    switch (COMB_CASE(elemBitwidthOf(res), getState(res))) {
    case COMB_CASE(8, State::B8):
    case COMB_CASE(16, State::B16):
    case COMB_CASE(32, State::B32):
      return {wrapThis(FunctionType::NONE, {})};
    case COMB_CASE(8, State::B8_2VL):
    case COMB_CASE(16, State::B16_2VL):
      return {wrapThis(FunctionType::INTLV2, {})};
    case COMB_CASE(8, State::B8_4VL):
      return {wrapThis(FunctionType::INTLV4, {})};
    default:
      return {};
    }
  }

  template <typename LayoutChangeOp>
  TreeSolves solveLayoutChangeProblem(LayoutChangeOp op) {
    auto src1 = op.getSrc1();
    auto src2 = op.getSrc2();
    auto res1 = op.getRes1();
    auto res2 = op.getRes2();
    auto layoutChange = op.getLayoutChange();
    if (getState(res1) != getState(res2))
      return {};
    // Treat as original op lowered from triton
    if (!layoutChange) {
      switch (COMB_CASE(elemBitwidthOf(src1), getState(res1))) {
      case (COMB_CASE(8, State::B8)):
        return {wrapThis(FunctionType::NONE,
                         {{src1, State::B8}, {src2, State::B8}})};
      case (COMB_CASE(16, State::B16)):
        return {wrapThis(FunctionType::NONE,
                         {{src1, State::B16}, {src2, State::B16}})};
      case (COMB_CASE(32, State::B32)):
        return {wrapThis(FunctionType::NONE,
                         {{src1, State::B32}, {src2, State::B32}})};
      case (COMB_CASE(8, State::B8_2VL)):
        return {wrapThis(FunctionType::INTLV2,
                         {{src1, State::B8}, {src2, State::B8}})};
      case (COMB_CASE(8, State::B8_4VL)):
        return {wrapThis(FunctionType::INTLV4,
                         {{src1, State::B8}, {src2, State::B8}})};
      case (COMB_CASE(16, State::B16_2VL)):
        return {wrapThis(FunctionType::INTLV2,
                         {{src1, State::B16}, {src2, State::B16}})};
      default:
        return {};
      }
    }

    if (layoutChange.value() == hivmave::Layout_Change::UNCHANGED)
      return solveProblemDefault(op);

    switch (COMB_CASE(layoutChange.value(), getState(res1))) {
    case COMB_CASE(hivmave::Layout_Change::DENSE, State::B16):
      return {wrapThis(FunctionType::NONE,
                       {{src1, State::B16_2VL}, {src2, State::B16_2VL}})};
    case COMB_CASE(hivmave::Layout_Change::DENSE, State::B8_2VL):
      return {wrapThis(FunctionType::NONE,
                       {{src1, State::B8_4VL}, {src2, State::B8_4VL}})};
    case COMB_CASE(hivmave::Layout_Change::DENSE, State::B8):
      return {wrapThis(FunctionType::NONE,
                       {{src1, State::B8_2VL}, {src2, State::B8_2VL}})};
    case COMB_CASE(hivmave::Layout_Change::SPARSE, State::B16_2VL):
      return {wrapThis(FunctionType::NONE,
                       {{src1, State::B16}, {src2, State::B16}})};
    case COMB_CASE(hivmave::Layout_Change::SPARSE, State::B8_2VL):
      return {
          wrapThis(FunctionType::NONE, {{src1, State::B8}, {src2, State::B8}})};
    case COMB_CASE(hivmave::Layout_Change::SPARSE, State::B8_4VL):
      return {wrapThis(FunctionType::NONE,
                       {{src1, State::B8_2VL}, {src2, State::B8_2VL}})};
    default:
      return {};
    }
  }

  TreeSolves solveProblemDefault(Operation *op) {
    SmallVector<Value> vecResults = getVectorResults(op);
    // suppose that su == sv
    if (vecResults.empty()) {
      return {};
    }
    SmallVector<std::pair<Value, State>> newInputs;
    for (auto operand : getVectorOperand(op)) {
      newInputs.push_back({operand, getState(vecResults[0])});
    }
    return {wrapThis(FunctionType::NONE, newInputs)};
  }

  TreeSolves solveVectorLayoutCastProblem(hivmave::VectorLayoutCastOp op) {
    auto src = op.getSrc();
    auto res = op.getRes();

    // VectorLayoutCastOp is a convergence point: the layout encoded in
    // the result type is the definitive constraint.
    auto resVecType = cast<VectorType>(res.getType());
    // Check for null layout attribute first. dyn_cast<void(VectorLayoutAttr)>
    // on a null/absent Attribute triggers an assertion in llvm::dyn_cast,
    // so we must verify the layout is present before casting.
    if (auto layout = resVecType.getLayout()) {
      if (auto layoutAttr = dyn_cast<hivmave::VectorLayoutAttr>(layout)) {
        auto memTypeAttr =
            dyn_cast<hivmave::VecMemTypeAttr>(layoutAttr.getMem());
        if (memTypeAttr) {
          State resState = memTypeAttr.getValue();
          // Converge: both result and source are constrained to the
          // type-encoded layout. If downstream resolved to a different
          // state, wrapThis will detect the conflict and prune.
          return {
              wrapThis(FunctionType::NONE, {{res, resState}, {src, resState}})};
        }
      }
    }

    // No layout attribute on result -> this is the "exit" side of a
    // constrainVectorLayout pair. The src has its layout encoded in its type.
    // Instead of propagating downstream constraints upstream (which causes
    // conflicts with src's type-encoded layout), enumerate all (src_state,
    // res_state) combinations to determine the appropriate INTLV/DINTLV
    // FunctionType. No constraint propagation to src.
    auto srcVecType = cast<VectorType>(src.getType());
    if (auto srcLayout = srcVecType.getLayout()) {
      if (auto srcLayoutAttr = dyn_cast<hivmave::VectorLayoutAttr>(srcLayout)) {
        auto srcMemTypeAttr =
            dyn_cast<hivmave::VecMemTypeAttr>(srcLayoutAttr.getMem());
        if (srcMemTypeAttr) {
          State srcState = srcMemTypeAttr.getValue();
          State resState = getState(res);
          switch (COMB_CASE(srcState, resState)) {
          // === Same layout -> NONE ===
          case COMB_CASE(State::B8, State::B8):
          case COMB_CASE(State::B16, State::B16):
          case COMB_CASE(State::B32, State::B32):
          case COMB_CASE(State::B8_2VL, State::B8_2VL):
          case COMB_CASE(State::B16_2VL, State::B16_2VL):
          case COMB_CASE(State::B8_4VL, State::B8_4VL):
            return {wrapThis(FunctionType::NONE, {{src, srcState}})};

          // === src denser -> res sparser (src_eff < res_eff) -> DINTLV ===
          case COMB_CASE(State::B8, State::B16):
          case COMB_CASE(State::B8, State::B8_2VL):
            return {wrapThis(FunctionType::DINTLV2, {{src, srcState}})};
          case COMB_CASE(State::B8, State::B32):
          case COMB_CASE(State::B8, State::B8_4VL):
          case COMB_CASE(State::B8, State::B16_2VL):
            return {wrapThis(FunctionType::DINTLV4, {{src, srcState}})};
          case COMB_CASE(State::B16, State::B32):
          case COMB_CASE(State::B16, State::B8_4VL):
          case COMB_CASE(State::B16, State::B16_2VL):
            return {wrapThis(FunctionType::DINTLV2, {{src, srcState}})};

          // === src sparser -> res denser (src_eff > res_eff) -> INTLV ===
          case COMB_CASE(State::B8_2VL, State::B8):
          case COMB_CASE(State::B16, State::B8):
            return {wrapThis(FunctionType::INTLV2, {{src, srcState}})};
          case COMB_CASE(State::B32, State::B8):
          case COMB_CASE(State::B8_4VL, State::B8):
          case COMB_CASE(State::B16_2VL, State::B8):
            return {wrapThis(FunctionType::INTLV4, {{src, srcState}})};
          case COMB_CASE(State::B32, State::B16):
          case COMB_CASE(State::B32, State::B8_2VL):
          case COMB_CASE(State::B8_4VL, State::B16):
          case COMB_CASE(State::B8_4VL, State::B8_2VL):
          case COMB_CASE(State::B16_2VL, State::B16):
          case COMB_CASE(State::B16_2VL, State::B8_2VL):
            return {wrapThis(FunctionType::INTLV2, {{src, srcState}})};

          // === Same eff width, src sparse -> res dense -> INTLV ===
          case COMB_CASE(State::B8_2VL, State::B16):
          case COMB_CASE(State::B16_2VL, State::B32):
            return {wrapThis(FunctionType::INTLV2, {{src, srcState}})};
          case COMB_CASE(State::B8_4VL, State::B32):
            return {wrapThis(FunctionType::INTLV4, {{src, srcState}})};

          // === Same eff width, src dense -> res sparse -> DINTLV ===
          case COMB_CASE(State::B16, State::B8_2VL):
          case COMB_CASE(State::B32, State::B16_2VL):
            return {wrapThis(FunctionType::DINTLV2, {{src, srcState}})};
          case COMB_CASE(State::B32, State::B8_4VL):
            return {wrapThis(FunctionType::DINTLV4, {{src, srcState}})};

          // Unrecognized combination -> fallback
          default:
            return {wrapThis(FunctionType::NONE, {{src, srcState}})};
          }
        }
      }
    }
    // Fallback: no constraint propagation
    return {wrapThis(FunctionType::NONE, {})};
  }
};

bool isVectorOp(Operation *op) {
  return llvm::any_of(op->getOperandTypes(),
                      [](Type tp) { return isa<VectorType>(tp); }) ||
         llvm::any_of(op->getResultTypes(),
                      [](Type tp) { return isa<VectorType>(tp); });
}

struct AnalyzeVectorLayoutPass
    : public impl::AnalyzeVectorLayoutBase<AnalyzeVectorLayoutPass> {
  using AnalyzeVectorLayoutBase<
      AnalyzeVectorLayoutPass>::AnalyzeVectorLayoutBase;

  struct SearchFrame {
    Operation *branchOp;
    size_t nextOp;
    TreeSolves alternatives;
    size_t nextAlternative = 0;
  };

  struct SearchCursor {
    TreeSolvePtr solve;
    size_t nextOp = 0;
    SmallVector<SearchFrame> searchStack;
  };

  struct SolveFailure {
    Operation *op;
    TreeSolvePtr solve;
    size_t solvedOpCount;
    size_t searchDepth;
    size_t initialSolveIndex;
  };

  struct SearchStatistics {
    size_t vectorOps = 0;
    size_t initialSolutions = 0;
    size_t attemptedOps = 0;
    size_t branchPoints = 0;
    size_t failedPaths = 0;
    size_t backjumps = 0;
    size_t backtracks = 0;
    size_t droppedFrames = 0;
    size_t maxSearchDepth = 0;
  };

  std::optional<SolveFailure> bestFailure;
  SearchStatistics searchStatistics;

public:
  void runOnOperation() override {
    auto solves = solveIt();
    if (solves.empty()) {
      signalPassFailure();
      auto &os = llvm::errs();
      os << "No Solve\n";
      os << "========== Vector Layout Analysis Failure ==========\n";
      os << "Search summary:\n";
      os << "  Vector operations: " << searchStatistics.vectorOps << "\n";
      os << "  Initial solutions: " << searchStatistics.initialSolutions
         << "\n";
      os << "  Operation attempts: " << searchStatistics.attemptedOps << "\n";
      os << "  Failed paths: " << searchStatistics.failedPaths << "\n";
      os << "  Branch points: " << searchStatistics.branchPoints << "\n";
      os << "  Conflict-directed backjumps: " << searchStatistics.backjumps
         << "\n";
      os << "  Chronological backtracks: " << searchStatistics.backtracks
         << "\n";
      os << "  Dropped unrelated frames: " << searchStatistics.droppedFrames
         << "\n";
      os << "  Maximum search depth: " << searchStatistics.maxSearchDepth
         << "\n";

      if (!bestFailure) {
        os << "No failed search path was recorded.\n";
        os << "======================================================\n";
        return;
      }

      const SolveFailure &failure = *bestFailure;
      Operation *failedOp = failure.op;
      os << "Deepest failed partial solution:\n";
      os << "  Initial solution: " << failure.initialSolveIndex + 1 << " / "
         << searchStatistics.initialSolutions << "\n";
      os << "  Solved vector operations: " << failure.solvedOpCount << " / "
         << searchStatistics.vectorOps << "\n";
      os << "  Search depth: " << failure.searchDepth << "\n";
      os << "Location: ";
      failedOp->getLoc().print(os);
      os << "\n";
      // Function passes may run alongside mutations of sibling functions.
      // Keep SSA numbering local and avoid implicit verification while printing
      // a failed operation, which may itself be invalid.
      AsmState asmState(getOperation(),
                        OpPrintingFlags().useLocalScope().printGenericOpForm());
      os << "Operation: ";
      failedOp->print(os, asmState);
      os << "\n";
      os << "Opcode: " << failedOp->getName() << "\n";
      os << "Operand types:\n";
      for (Value operand : failedOp->getOperands())
        os << "  " << operand.getType() << "\n";
      os << "Result types:\n";
      for (Value result : failedOp->getResults())
        os << "  " << result.getType() << "\n";
      os << "Vector states used by the failed operation:\n";
      for (Value result : failedOp->getResults()) {
        if (!isa<VectorType>(result.getType()))
          continue;
        os << "  Result: ";
        result.printAsOperand(os, asmState);
        os << "  State: ";
        auto state = failure.solve->inputs.find(result);
        if (state == failure.solve->inputs.end())
          os << "<unassigned>\n";
        else
          os << state->second << "\n";
      }
      for (Value operand : failedOp->getOperands()) {
        if (!isa<VectorType>(operand.getType()))
          continue;
        os << "  Operand: ";
        operand.printAsOperand(os, asmState);
        os << "  State: ";
        auto state = failure.solve->inputs.find(operand);
        if (state == failure.solve->inputs.end())
          os << "<unassigned>\n";
        else
          os << state->second << "\n";
      }

      os << "\nPossible causes and solutions:\n";
      os << "  1. The operation may not have been lowered to the HIVMAVE "
            "dialect before VectorLayout analysis.\n";
      os << "     -> If using -analyze-vector-layout standalone: lower all "
            "vector ops to HIVMAVE first.\n";
      os << "     -> If running end-to-end: an upstream pass failed to "
            "lower this op. Op: "
         << failedOp->getName() << "\n";
      os << "  2. The operation type may not be handled in solveProblem "
            "TypeSwitch.\n";
      os << "     -> Add a new Case for " << failedOp->getName()
         << " in solveProblem().\n";
      os << "  3. The specific VecMemType combination is not supported by "
            "this op.\n";
      os << "     -> Check COMB_CASE branches in the corresponding "
            "solveProblem function.\n";
      os << "  4. Conflicting layout requirements from multiple consumers.\n";
      os << "     -> Check if the operands/results have incompatible layout "
            "constraints.\n";
      os << "  5. Unsupported element bitwidth (only 1/8/16/32 are "
            "supported).\n";
      os << "     -> Verify all vector types have supported bitwidths.\n";
      os << "======================================================\n";
      return;
    }
    if (failed(applySolve(solves[0]))) {
      signalPassFailure();
      llvm::errs() << "Failed to apply solve\n";
      return;
    }
  }

  LogicalResult applySolve(TreeSolvePtr solve) {
    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);
    auto inputs = solve->inputs;
    auto curStep = solve->solveStep;
    while (curStep != nullptr) {
      auto op = curStep->problem;
      if (!setFunctionAttr(rewriter, op, curStep->problemSolve)) {
        llvm::errs() << "Solve for " << op->getName() << "is not valid\n";
        return failure();
      }
      if (isa<hivmave::VectorLayoutCastOp>(op)) {
        // Entry side: result already has type-encoded layout from IR. Skip
        // to avoid overwriting it. Constraint already enforced during solve.
        // Exit side: result has no layout. Set it to the solver-resolved
        // state so downstream ops (e.g. preg.xor) see consistent types.
        auto castVecType = cast<VectorType>(op->getResult(0).getType());
        if (!castVecType.getLayout())
          setResultVecTypeAttr(op, rewriter, inputs);
      } else if (auto forOp = dyn_cast<scf::ForOp>(op))
        setForOpLayoutAttr(forOp, rewriter);
      else if (auto callOp = dyn_cast<func::CallOp>(op))
        legalizeCallOp(callOp, rewriter);
      else
        setResultVecTypeAttr(op, rewriter, inputs);
      curStep = curStep->subSolveStep;
    }
    return success();
  }

  TreeSolves initializeSolutions() {
    auto funcOp = getOperation();
    SmallVector<Value> noUserVecValues;
    funcOp->walk([&](Operation *op) {
      for (auto res : op->getResults()) {
        if (isa<VectorType>(res.getType()) && res.use_empty()) {
          DBG(llvm::dbgs() << "No user vector: " << res);
          noUserVecValues.push_back(res);
        }
      }
    });

    if (noUserVecValues.empty())
      return {std::make_shared<TreeSolve>()};

    // For each dangling vector, enumerate all possible states by element
    // bitwidth and compute Cartesian product to form all possible input
    // combinations.
    std::vector<SmallVector<std::pair<Value, State>>> allInsCombine;
    for (auto vec : noUserVecValues) {
      auto bitwidth = cast<VectorType>(vec.getType()).getElementTypeBitWidth();
      if (bitwidth == 64)
        bitwidth = 32;
      SmallVector<std::pair<Value, State>> tmpIns;
      switch (bitwidth) {
      case 1: {
        tmpIns.push_back({vec, State::B8});
        tmpIns.push_back({vec, State::B16});
        tmpIns.push_back({vec, State::B32});
      }; break;
      case 8: {
        tmpIns.push_back({vec, State::B8});
        tmpIns.push_back({vec, State::B8_2VL});
        tmpIns.push_back({vec, State::B8_4VL});
      }; break;
      case 16: {
        tmpIns.push_back({vec, State::B16});
        tmpIns.push_back({vec, State::B16_2VL});
      }; break;
      case 32:
        tmpIns.push_back({vec, State::B32});
        break;
      default:
        break;
      }

      if (allInsCombine.empty()) {
        for (auto tmpIn : tmpIns)
          allInsCombine.push_back({tmpIn});
      } else {
        std::vector<SmallVector<std::pair<Value, State>>> newAllInsCombine;
        for (auto tmpIn : tmpIns) {
          for (auto &insCombine : allInsCombine) {
            SmallVector<std::pair<Value, State>> newInsCombine(
                insCombine.begin(), insCombine.end());
            newInsCombine.push_back(tmpIn);
            newAllInsCombine.push_back(std::move(newInsCombine));
          }
        }
        allInsCombine = std::move(newAllInsCombine);
      }
    }

    TreeSolves solves;
    for (auto &insCombine : allInsCombine) {
      DenseMap<Value, State> inputs;
      for (auto [v, s] : insCombine)
        inputs.insert({v, s});
      solves.push_back(std::make_shared<TreeSolve>(std::move(inputs), nullptr));
    }
    return solves;
  }

  std::optional<size_t>
  findConflictFrame(const TreeSolvePtr &solve,
                    ArrayRef<SearchFrame> searchStack,
                    ArrayRef<Value> conflictValues) const {
    auto canChangeConflictState = [&](const SearchFrame &frame) {
      // Only untried alternatives can resolve the current conflict.
      for (size_t alternative = frame.nextAlternative;
           alternative < frame.alternatives.size(); ++alternative) {
        const auto &alternativeInputs = frame.alternatives[alternative]->inputs;
        for (Value value : conflictValues) {
          auto currentState = solve->inputs.find(value);
          auto alternativeState = alternativeInputs.find(value);
          if (currentState != solve->inputs.end() &&
              alternativeState != alternativeInputs.end() &&
              currentState->second != alternativeState->second)
            return true;
        }
      }
      return false;
    };

    for (size_t i = searchStack.size(); i > 0; --i) {
      if (canChangeConflictState(searchStack[i - 1]))
        return i - 1;
    }
    return std::nullopt;
  }

  void recordFailure(Operation *op, const TreeSolvePtr &solve,
                     size_t solvedOpCount, size_t searchDepth,
                     size_t initialSolveIndex) {
    ++searchStatistics.failedPaths;
    // Failed paths may be exponential. Keep aggregate counts and one bounded,
    // representative path: the one that progressed furthest through the IR.
    if (!bestFailure || solvedOpCount > bestFailure->solvedOpCount) {
      bestFailure = SolveFailure{op, solve, solvedOpCount, searchDepth,
                                 initialSolveIndex};
    }
    DBG(llvm::dbgs() << "Reject path at " << op->getName()
                     << ": solved vector ops = " << solvedOpCount << " / "
                     << searchStatistics.vectorOps
                     << ", search depth = " << searchDepth
                     << ", known states = " << solve->inputs.size(););
  }

  void advanceWithCandidates(Operation *op, TreeSolves candidates,
                             SearchCursor &search) {
    assert(!candidates.empty() && "expected at least one candidate");
    size_t candidateCount = candidates.size();
    search.solve = candidates.front();
    if (candidateCount == 1)
      return;

    candidates.erase(candidates.begin());
    search.searchStack.push_back(
        SearchFrame{op, search.nextOp, std::move(candidates)});
    ++searchStatistics.branchPoints;
    searchStatistics.maxSearchDepth =
        std::max(searchStatistics.maxSearchDepth, search.searchStack.size());
    DBG(llvm::dbgs() << "Branch at " << op->getName()
                     << ": candidates = " << candidateCount
                     << ", selected = 1, deferred = " << candidateCount - 1
                     << ", search depth = " << search.searchStack.size(););
  }

  bool tryConflictBackjump(Operation *failedOp, ArrayRef<Value> conflictValues,
                           SearchCursor &search) {
    std::optional<size_t> conflictFrame =
        findConflictFrame(search.solve, search.searchStack, conflictValues);
    if (!conflictFrame)
      return false;

    size_t oldDepth = search.searchStack.size();
    size_t droppedFrames = oldDepth - (*conflictFrame + 1);
    // Drop newer branches which cannot affect the failed operation.
    search.searchStack.resize(*conflictFrame + 1);
    SearchFrame &frame = search.searchStack.back();
    size_t selectedAlternative = frame.nextAlternative++;
    ++searchStatistics.backjumps;
    searchStatistics.droppedFrames += droppedFrames;
    DBG(llvm::dbgs() << "Conflict-directed backjump from "
                     << failedOp->getName() << " to "
                     << frame.branchOp->getName() << ": dropped newer frames = "
                     << droppedFrames << ", selected deferred alternative = "
                     << selectedAlternative + 1 << " / "
                     << frame.alternatives.size()
                     << ", resume operation index = " << frame.nextOp;);
    search.solve = frame.alternatives[selectedAlternative];
    search.nextOp = frame.nextOp;
    return true;
  }

  bool tryChronologicalBacktrack(Operation *failedOp, SearchCursor &search) {
    [[maybe_unused]] size_t poppedFrames = 0;
    while (!search.searchStack.empty()) {
      SearchFrame &frame = search.searchStack.back();
      if (frame.nextAlternative < frame.alternatives.size()) {
        size_t selectedAlternative = frame.nextAlternative++;
        ++searchStatistics.backtracks;
        DBG(llvm::dbgs() << "Chronological backtrack from "
                         << failedOp->getName() << " to "
                         << frame.branchOp->getName()
                         << ": popped exhausted frames = " << poppedFrames
                         << ", selected deferred alternative = "
                         << selectedAlternative + 1 << " / "
                         << frame.alternatives.size()
                         << ", resume operation index = " << frame.nextOp;);
        search.solve = frame.alternatives[selectedAlternative];
        search.nextOp = frame.nextOp;
        return true;
      }
      search.searchStack.pop_back();
      ++poppedFrames;
    }

    DBG(llvm::dbgs() << "No chronological backtrack candidate after failure at "
                     << failedOp->getName()
                     << "; popped exhausted frames = " << poppedFrames;);
    return false;
  }

  bool recoverFromFailure(Operation *failedOp, SearchCursor &search) {
    // A failure only depends on the vector states read by this operation.
    // Prefer the newest branch which can change one of those states, then use
    // chronological backtracking as the completeness-preserving fallback.
    SmallVector<Value> conflictValues =
        search.solve->getVectorOperand(failedOp);
    llvm::append_range(conflictValues,
                       search.solve->getVectorResults(failedOp));
    if (tryConflictBackjump(failedOp, conflictValues, search))
      return true;
    return tryChronologicalBacktrack(failedOp, search);
  }

  TreeSolvePtr solveInitialSolution(ArrayRef<Operation *> ops,
                                    TreeSolvePtr initialSolve,
                                    size_t initialSolveIndex,
                                    size_t initialSolveCount) {
    SearchCursor search{std::move(initialSolve), ops.size(), {}};
    DBG(llvm::dbgs() << "Try initial solution " << initialSolveIndex + 1
                     << " / " << initialSolveCount;);

    while (search.nextOp > 0) {
      Operation *op = ops[--search.nextOp];
      ++searchStatistics.attemptedOps;
      TreeSolves candidates = getSolveSpace(op, search.solve);
      if (!candidates.empty()) {
        advanceWithCandidates(op, std::move(candidates), search);
        continue;
      }

      size_t solvedOpCount = ops.size() - search.nextOp - 1;
      recordFailure(op, search.solve, solvedOpCount, search.searchStack.size(),
                    initialSolveIndex);
      if (recoverFromFailure(op, search))
        continue;

      DBG(llvm::dbgs() << "Initial solution " << initialSolveIndex + 1 << " / "
                       << initialSolveCount << " exhausted after failure at "
                       << op->getName(););
      return nullptr;
    }
    return search.solve;
  }

  SmallVector<Operation *> collectVectorOps() {
    SmallVector<Operation *> ops;
    getOperation()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isVectorOp(op))
        ops.push_back(op);
    });
    return ops;
  }

  TreeSolves solveIt() {
    bestFailure.reset();
    searchStatistics = {};

    SmallVector<Operation *> ops = collectVectorOps();
    TreeSolves initialSolves = initializeSolutions();
    searchStatistics.vectorOps = ops.size();
    searchStatistics.initialSolutions = initialSolves.size();
    DBG(llvm::dbgs() << "Start vector layout search: vector ops = "
                     << searchStatistics.vectorOps << ", initial solutions = "
                     << searchStatistics.initialSolutions;);

    // Only the first complete solution is applied. Each initial solution is
    // searched depth-first without materializing independent branch products.
    for (size_t i = 0; i < initialSolves.size(); ++i) {
      TreeSolvePtr solve =
          solveInitialSolution(ops, initialSolves[i], i, initialSolves.size());
      if (solve)
        return {solve};
    }
    return {};
  }

  /// Prunes solutions in which a masked store can only write part of its
  /// destination.
  ///
  /// `VFMaskedStoreOp` is lowered by a single VSTS that consumes exactly one
  /// vector register: `changeStoreVectorType` re-casts the stored value to one
  /// register worth of lanes and `AVEStorePattern` rewrites NORM_B* to PK/PK4
  /// for the packed layouts, so the dist mode always processes one register.
  /// How many lanes that write covers is a property of the layout (see
  /// getLayoutCoveredLanes), so a layout covering fewer lanes than the
  /// destination needs silently leaves the rest of it untouched, e.g. B8_4VL
  /// for a 128 element i8 row is stored by PK4, which only fills 64 of the 128
  /// bytes.
  ///
  /// Deliberately restricted to masked stores: VFStoreWithStrideOp densifies a
  /// multi-register value with dintlv before storing it, and element-wise /
  /// cast ops legitimately process several registers, so a blanket limit would
  /// make valid IR unsolvable.
  TreeSolves dropTruncatingStoreLayouts(Operation *op,
                                        TreeSolves candidates) const {
    auto store = dyn_cast<hivmave::VFMaskedStoreOp>(op);
    if (!store)
      return candidates;

    std::optional<int64_t> storedElements = getStoredElementCount(store);
    if (!storedElements)
      return candidates;

    SmallVector<Value> accessValues{store.getVal(), store.getMask()};
    llvm::erase_if(candidates, [&](const TreeSolvePtr &candidate) {
      return llvm::any_of(accessValues, [&](Value value) {
        auto state = candidate->inputs.find(value);
        return state != candidate->inputs.end() &&
               !isLayoutWritableFor(value, state->second, *storedElements);
      });
    });
    return candidates;
  }

  TreeSolves getSolveSpace(Operation *op, const TreeSolvePtr &solve) {
    DBG(llvm::dbgs() << "Solving problem of: " << *op;);
    TreeSolves candidates = solve->solveProblem(op);
    size_t candidateCount = candidates.size();
    candidates = dropTruncatingStoreLayouts(op, std::move(candidates));
    DBG(if (candidates.size() != candidateCount) {
      llvm::dbgs()
          << "Dropped " << candidateCount - candidates.size()
          << " candidate(s) whose store layout covers only part of the "
             "destination";
    };);
    DBG(llvm::dbgs() << "Current path produced " << candidates.size()
                     << " candidate(s)";);
    return candidates;
  }
};
} // namespace

std::unique_ptr<Pass> hivmave::createAnalyzeVectorLayoutPass() {
  return std::make_unique<AnalyzeVectorLayoutPass>();
}
