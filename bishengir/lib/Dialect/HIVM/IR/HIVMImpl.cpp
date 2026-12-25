//===------------------ HIVMImpl.cpp - HIVM implementation ----------------===//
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

#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/LLVMCompat.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include <algorithm>

#define DEBUG_TYPE "hivm-impl"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")
#define LLDBG(X)                                                               \
  LLVM_DEBUG(DBGS() << __FILE__ << ":" << __LINE__ << " " << X << "\n")

using namespace mlir::utils::debugger;

namespace mlir {
using namespace utils;
namespace hivm {
std::optional<int> findIdx(SmallVector<Value> valueVec, Value v) {
  auto it = std::find(valueVec.begin(), valueVec.end(), v);
  if (it != valueVec.end()) {
    return it - valueVec.begin();
  }
  return std::nullopt;
}

static bool isIgnoredOp(Operation *op) {
  return isa<tensor::DimOp, annotation::MarkOp>(op);
}

template <typename Container>
static Container filterNonIgnoredOps(const Container &container) {
  auto filteredRange = llvm::make_filter_range(
      container, [](Operation *op) { return !isIgnoredOp(op); });
  return Container(filteredRange.begin(), filteredRange.end());
}

int64_t getUsersNum(Value v) {
  auto users = filterNonIgnoredOps(
      DenseSet<Operation *>(v.getUsers().begin(), v.getUsers().end()));

  // DebugOp and FixpipeOp used for DebugOp cannot be as a user.
  for (auto it = users.begin(); it != users.end();) {
    if (isa<DebugOp>(*it) ||
        (isa<FixpipeOp>(*it) &&
         dyn_cast<FixpipeOp>(*it)->getAttr(usedForDebugOp))) {
      users.erase(it++);
    } else {
      ++it;
    }
  }
  return users.size();
}

bool isLocalMatmulInit(Operation *op, Value v) {
  if (auto matmulOp = dyn_cast_if_present<hivm::LocalMatmulLikeOpInterface>(op))
    return matmulOp.getMatmulC() == v;
  return false;
}

static ValueRange getForwardedOperands(Operation *terminator) {
  if (auto condOp = dyn_cast<scf::ConditionOp>(terminator))
    return condOp.getArgs();
  return terminator->getOperands();
}

static void
getTerminatorSuccessorRegions(Operation *terminator,
                              RegionBranchOpInterface branchOp,
                              SmallVectorImpl<RegionSuccessor> &successors) {
  SmallVector<Attribute> operandAttrs(terminator->getNumOperands());
  if (auto termIface =
          dyn_cast<RegionBranchTerminatorOpInterface>(terminator)) {
    termIface.getSuccessorRegions(operandAttrs, successors);
    return;
  }
  branchOp.getSuccessorRegions(*terminator->getParentRegion(), successors);
}

static bool userCanReachMatmulOuts(Value current,
                                   SmallPtrSet<Value, 16> &visited) {
  if (!visited.insert(current).second)
    return false;

  for (OpOperand &use : current.getUses()) {
    Operation *user = use.getOwner();
    if (isa<DebugOp, annotation::MarkOp, tensor::DimOp>(user))
      continue;
    if (isa<FixpipeOp>(user))
      continue;

    if (isLocalMatmulInit(user, current))
      return true;
    if (isa<hivm::LocalMatmulLikeOpInterface>(user))
      continue;

    if (auto loopOp = dyn_cast<LoopLikeOpInterface>(user)) {
      auto barg = getTiedBlockArgument(loopOp, use);
      if (barg) {
        if (userCanReachMatmulOuts(barg, visited))
          return true;
        continue;
      }
    }

    if (user->hasTrait<OpTrait::ReturnLike>() ||
        isa<RegionBranchTerminatorOpInterface>(user)) {
      auto branchOp = dyn_cast<RegionBranchOpInterface>(user->getParentOp());
      if (!branchOp)
        continue;

      auto idx = findIdx(llvm::to_vector(getForwardedOperands(user)), current);
      if (!idx.has_value())
        continue;

      SmallVector<RegionSuccessor> successors;
      getTerminatorSuccessorRegions(user, branchOp, successors);
      for (const RegionSuccessor &successor : successors) {
        ValueRange inputs = compat::getSuccessorInputs(branchOp, successor);
        if (static_cast<size_t>(idx.value()) >= inputs.size())
          continue;
        if (userCanReachMatmulOuts(inputs[idx.value()], visited))
          return true;
      }
      continue;
    }

    if (auto extractSliceOp = dyn_cast<tensor::ExtractSliceOp>(user)) {
      if (userCanReachMatmulOuts(extractSliceOp.getResult(), visited))
        return true;
      continue;
    }

    if (auto insertSliceOp = dyn_cast<tensor::InsertSliceOp>(user)) {
      if (userCanReachMatmulOuts(insertSliceOp.getResult(), visited))
        return true;
      continue;
    }

    if (user->getNumResults() == 1 &&
        userCanReachMatmulOuts(user->getResult(0), visited))
      return true;
  }
  return false;
}

bool anyUserReachesMatmulOuts(Value v) {
  SmallPtrSet<Value, 16> visited;
  return userCanReachMatmulOuts(v, visited);
}

bool traceSingleChainUser(
    Value v, const std::function<bool(Operation *, Value v)> &isMatchedOp) {
  auto users = filterNonIgnoredOps(
      DenseSet<Operation *>(v.getUsers().begin(), v.getUsers().end()));

  // DebugOp and FixpipeOp used for DebugOp cannot be as a user.
  for (auto it = users.begin(); it != users.end();) {
    if (isa<DebugOp>(*it) ||
        (isa<FixpipeOp>(*it) &&
         dyn_cast<FixpipeOp>(*it)->getAttr(usedForDebugOp))) {
      users.erase(it++);
    } else {
      ++it;
    }
  }
  LDBG("Here computin for value " << v << " " << users.size());
  if (users.size() != 1)
    return false;
  Operation *curOperation = *users.begin();
  LDBG("Current operation " << *curOperation);
  if (isMatchedOp(curOperation, v))
    return true;

  if (curOperation->getDialect()->getNamespace() ==
      HIVMDialect::getDialectNamespace()) {
    return false;
  }

  if (auto extractSliceOp =
          dyn_cast_if_present<tensor::ExtractSliceOp>(curOperation)) {
    return traceSingleChainUser(extractSliceOp.getResult(), isMatchedOp);
  }

  if (auto insertSliceOp =
          dyn_cast_if_present<tensor::InsertSliceOp>(curOperation)) {
    return traceSingleChainUser(insertSliceOp.getResult(), isMatchedOp);
  }

  if (isa<LoopLikeOpInterface>(curOperation)) {
    auto loop = dyn_cast_if_present<LoopLikeOpInterface>(curOperation);
    auto initArgs = loop.getInits();
    auto it = std::find(initArgs.begin(), initArgs.end(), v);
    int initIndx = it == initArgs.end() ? -1 : it - initArgs.begin();
    if (initIndx >= 0) {
      bool hasTraceMmad =
          traceSingleChainUser(loop.getRegionIterArgs()[initIndx], isMatchedOp);
      if (getUsersNum(initArgs[initIndx]) == 1 && hasTraceMmad)
        return true;
      return false;
    }
  }

  if (isa<LoopLikeOpInterface>(curOperation->getParentOp()) &&
      isa<scf::YieldOp>(curOperation)) {
    auto loopLikeOp =
        dyn_cast_if_present<LoopLikeOpInterface>(curOperation->getParentOp());
    SmallVector<Value> yieldValues =
        llvm::to_vector(loopLikeOp.getYieldedValues());
    auto idx = findIdx(yieldValues, v);
    if (idx.has_value()) {
      auto loopResults = loopLikeOp.getLoopResults();
      if (!loopResults) {
        // getLoopResults() returns nullopt for scf.while
        if (auto whileOp = dyn_cast<scf::WhileOp>(curOperation->getParentOp()))
          return traceSingleChainUser(whileOp.getResult(idx.value()),
                                      isMatchedOp);
        return false;
      }
      auto forResult = loopResults.value()[idx.value()];
      return traceSingleChainUser(forResult, isMatchedOp);
    }
  }

  if (isa<scf::WhileOp>(curOperation->getParentOp()) &&
      isa<scf::ConditionOp>(curOperation)) {
    auto whileOp = cast<scf::WhileOp>(curOperation->getParentOp());
    auto condOp = cast<scf::ConditionOp>(curOperation);
    SmallVector<Value> argsValue = llvm::to_vector(condOp.getArgs());
    auto idx = findIdx(argsValue, v);
    if (idx.has_value())
      return traceSingleChainUser(
          whileOp.getAfter().front().getArgument(idx.value()), isMatchedOp);
  }

  if (isa<scf::IfOp>(curOperation->getParentOp()) &&
      isa<scf::YieldOp>(curOperation)) {
    auto scfIfOp = dyn_cast_if_present<scf::IfOp>(curOperation->getParentOp());
    SmallVector<Value> thenYieldValues =
        llvm::to_vector(scfIfOp.thenYield().getResults());
    auto idxScfIfThen = findIdx(thenYieldValues, v);
    if (idxScfIfThen.has_value()) {
      auto ifResult = scfIfOp.getResults()[idxScfIfThen.value()];
      return traceSingleChainUser(ifResult, isMatchedOp);
    }

    if (!scfIfOp.getElseRegion().empty()) {
      SmallVector<Value> elseYieldValues =
          llvm::to_vector(scfIfOp.elseYield().getResults());
      auto idxScfIfElse = findIdx(elseYieldValues, v);
      if (idxScfIfElse.has_value()) {
        auto ifResult = scfIfOp.getResults()[idxScfIfElse.value()];
        return traceSingleChainUser(ifResult, isMatchedOp);
      }
    }
  }

  if (curOperation->getResults().size() > 1)
    return false;

  if (!curOperation->getResults().empty()) {
    auto dst = curOperation->getResults()[0];
    if (getUsersNum(dst) != 1)
      return false;
    return traceSingleChainUser(dst, isMatchedOp);
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Broadcasting Scalar
//===----------------------------------------------------------------------===//

hivm::VBrcOp brcScalar(RewriterBase &rewriter, Location loc,
                       TypedAttr initValue, Value targetTensor) {
  TypeRange resultTypeRange;
  if (llvm::isa<TensorType>(targetTensor.getType())) {
    assert(targetTensor.getDefiningOp<tensor::EmptyOp>() &&
           "definingOp must be tensor::EmptyOp!");
    auto defOp = targetTensor.getDefiningOp<tensor::EmptyOp>();
    resultTypeRange = TypeRange(defOp.getODSResults(0));
  }
  Value init = rewriter.create<arith::ConstantOp>(loc, initValue);
  auto VBrcOp = rewriter.create<hivm::VBrcOp>(
      loc, resultTypeRange, init, targetTensor,
      rewriter.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
  return VBrcOp;
}

std::optional<Operation *>
createEltwiseOpByAtomicKind(OpBuilder &builder, Location loc,
                            TypeRange resTypeRange, ValueRange src,
                            ValueRange dst, hivm::AtomicKind atomicKind) {
  switch (atomicKind) {
  case hivm::AtomicKind::ADD:
    return builder.create<hivm::VAddOp>(loc, resTypeRange, src, dst);
  case hivm::AtomicKind::MIN:
  case hivm::AtomicKind::UMIN:
    return builder.create<hivm::VMinOp>(loc, resTypeRange, src, dst);
  case hivm::AtomicKind::MAX:
  case hivm::AtomicKind::UMAX:
    return builder.create<hivm::VMaxOp>(loc, resTypeRange, src, dst);
  case hivm::AtomicKind::AND:
    return builder.create<hivm::VAndOp>(loc, resTypeRange, src, dst);
  case hivm::AtomicKind::OR:
    return builder.create<hivm::VOrOp>(loc, resTypeRange, src, dst);
  case hivm::AtomicKind::XOR:
    return builder.create<hivm::VXorOp>(loc, resTypeRange, src, dst);
  default:
    return std::nullopt;
  }
}

std::optional<TFuncCoreType> queryFuncCoreType(Operation *funcOp) {
  if (!funcOp) {
    return std::nullopt;
  }
  if (!isa_and_present<func::FuncOp>(funcOp)) {
    return std::nullopt;
  }

  if (funcOp->hasAttr(hivm::VectorFunctionAttr::name))
    return hivm::TFuncCoreType::AIV;

  auto tFuncCoreTypeAttr = funcOp->getAttrOfType<hivm::TFuncCoreTypeAttr>(
      hivm::TFuncCoreTypeAttr::name);
  if (tFuncCoreTypeAttr) {
    return tFuncCoreTypeAttr.getFuncCoreType();
  }
  return std::nullopt;
}

// TODO: Refactor, expand getCoreType of copy op
bool isCopytoL1(Operation *op) {
  if (!isa<hivm::CopyOp>(op))
    return false;

  auto copy = dyn_cast<hivm::CopyOp>(op);
  auto maybeAlloc = traceDefOp<memref::AllocOp>(copy.getDst());
  if (!maybeAlloc.has_value())
    return false;
  auto allocOp = dyn_cast<memref::AllocOp>(maybeAlloc.value());
  auto mayAddrSpace =
      mlir::hivm::getOptionalHIVMAddressSpace(allocOp.getMemref().getType());
  if (mayAddrSpace.has_value())
    return mayAddrSpace.value() == AddressSpace::L1;
  return false;
}

FailureOr<TCoreType> getCoreType(Operation *op) {
  if (!op)
    return failure();
  // VF calls and copies to L1 run on VECTOR even with an explicit core type.
  if (isVFCall(op) || isCopytoL1(op))
    return TCoreType::VECTOR;

  // Prefer an explicit core type when it resolves placement.
  auto coreTypeAttr =
      op->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  if (coreTypeAttr) {
    TCoreType coreType = coreTypeAttr.getTcoretype();
    if (coreType != TCoreType::CUBE_OR_VECTOR)
      return coreType;
  }

  // SplitMixedIfConditionals records single-core placement on conditionals.
  if (isa<scf::IfOp>(op)) {
    if (op->hasAttr(kCubeOnlyAttrName))
      return TCoreType::CUBE;
    if (op->hasAttr(kVecOnlyAttrName))
      return TCoreType::VECTOR;
  }

  // CV pipelining records scope placement in hivm.loop_core_type. Keep this
  // lookup specific to scopes so annotateOpOperand can visit unresolved loops.
  if (isa<scope::ScopeOp>(op)) {
    auto loopCoreTypeAttr = op->getAttrOfType<hivm::TCoreTypeAttr>(
        hivm::kPipelinedLoopCoreTypeAttrName);
    if (loopCoreTypeAttr &&
        loopCoreTypeAttr.getTcoretype() != TCoreType::CUBE_OR_VECTOR)
      return loopCoreTypeAttr.getTcoretype();
  }

  // Use the first concrete core-type marker on the first result.
  if (op->getNumResults() > 0) {
    for (Operation *user : op->getResult(0).getUsers()) {
      if (!isa<annotation::MarkOp>(user))
        continue;
      auto marker = user->getAttrOfType<hivm::TCoreTypeMarkerAttr>(
          hivm::TCoreTypeMarkerAttr::name);
      if (marker && marker.getTcoretype() != TCoreType::CUBE_OR_VECTOR)
        return marker.getTcoretype();
    }
  }

  // Query the op's core-type traits and inference interface.
  auto opCoreType = hivm::detail::queryCoreTypeHelper(op);
  if (opCoreType && opCoreType.value() != TCoreType::CUBE_OR_VECTOR)
    return opCoreType.value();

  // Resolve call placement from the callee's function core type.
  if (auto callOp = dyn_cast_or_null<func::CallOp>(op)) {
    auto fnName = callOp.getCallee();
    auto fn =
        op->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>(fnName);
    if (!fn) {
      op->emitError() << "reference to undefined function '" << fnName << "'";
      return {};
    }
    auto funcCoreType = queryFuncCoreType(fn);
    if (!funcCoreType.has_value()) {
      op->emitError() << "function core type is unknown for '" << fnName << "'";
      return {};
    }
    return kTFuncCoreType2TCoreType.at(funcCoreType.value());
  }

  // Loops that contain extracted scalar UB accesses run on VECTOR.
  if (auto forOp = dyn_cast_or_null<scf::ForOp>(op)) {
    if (auto attr = forOp->getAttr(ExtractLoadStoreAttr)) {
      return TCoreType::VECTOR;
    }
  }

  return TCoreType::CUBE_OR_VECTOR;
}

Value getScalarAtomicDst(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<ScalarAtomicCasOp, ScalarAtomicXchgOp, ScalarAtomicAddOp,
            ScalarAtomicMaxOp, ScalarAtomicMinOp>(
          [](auto atomic) { return atomic.getDst(); })
      .Default(Value{});
}

bool isScalarLike(Type type) {
  ShapedType memrefType = dyn_cast<ShapedType>(type);
  return !memrefType || memrefType.getRank() == 1;
}

bool isIdentityStrides(MemRefType shapedType) {
  auto stridedLayout = dyn_cast<StridedLayoutAttr>(shapedType.getLayout());
  if (!stridedLayout)
    return true;
  return stridedLayout.isIdentity();
}

using AlignInfoMap = SmallVector<int64_t>;
SmallVector<int64_t> getAlignedSizes(ArrayRef<int64_t> baseSizes,
                                     AlignInfoMap &alignInfo) {
  auto rank = baseSizes.size();
  SmallVector<int64_t> alignedSizes(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    alignedSizes[i] =
        static_cast<int64_t>(llvm::divideCeil(baseSizes[i], alignInfo[i])) *
        alignInfo[i];
  }
  return alignedSizes;
}

Type getAnnotationMarkByteAlignment(Value value) {
  SmallVector<Operation *> annotateMarks =
      utils::getAllAnnotateOpsWithAttr(value, StrideAlignDimsAttr::name);

  auto shapedType = cast<ShapedType>(value.getType());
  auto rank = shapedType.getRank();
  AlignInfoMap strideAlignElems(rank, 1);
  auto elemType = getElementTypeOrSelf(shapedType);
  for (auto annotateMark : annotateMarks) {
    auto markOp = cast<annotation::MarkOp>(annotateMark);
    auto alignDims = markOp->getAttrOfType<DenseI32ArrayAttr>(
        hivm::StrideAlignDimsAttr::name);
    auto alignBytes = markOp->getAttrOfType<DenseI32ArrayAttr>(
        hivm::StrideAlignValueInByteAttr::name);
    if (alignDims == nullptr || alignBytes == nullptr || alignDims.empty() ||
        alignBytes.empty() || alignDims.size() != alignBytes.size()) {
      // no stride align if no effective align dims and bytes
      continue;
    }
    for (int i = 0; i < alignBytes.size(); ++i) {
      assert(alignBytes[i] * 8 % elemType.getIntOrFloatBitWidth() == 0);
      auto alignElemNum = alignBytes[i] * 8 /
                          static_cast<int>(elemType.getIntOrFloatBitWidth());
      strideAlignElems[alignDims[i]] =
          std::lcm(strideAlignElems[alignDims[i]], alignElemNum);
    }
  }

  for (int i = 1; i < rank; i++) {
    strideAlignElems[rank - 1 - i] = std::lcm(
        strideAlignElems[rank - 1 - i], strideAlignElems[rank - 1 - i + 1]);
  }

  // check if it is already aligned, if so return orignal type, otherwise
  // set new type with new stride
  auto memrefType = cast<MemRefType>(shapedType);
  bool isAlreadyAligned = true;
  auto [strides, offset] = utils::getStridesAndOffsetCompat(memrefType);
  llvm::SmallVector<int64_t> alignedStrides(rank, 1);
  for (int64_t i = 0; i < rank; i++) {
    if (strideAlignElems[i] == 1) {
      alignedStrides[i] = strides[i];
      continue;
    }
    if (ShapedType::isDynamic(strides[i])) {
      isAlreadyAligned = false;
      alignedStrides[i] = ShapedType::kDynamic;
      continue;
    }
    alignedStrides[i] = util::ceilFactor(strides[i], strideAlignElems[i]);
    if (strides[i] != alignedStrides[i]) {
      isAlreadyAligned = false;
    }
  }
  if (isAlreadyAligned) {
    return memrefType;
  }
  auto alignedMemRefType = MemRefType::get(
      shapedType.getShape(), shapedType.getElementType(),
      StridedLayoutAttr::get(memrefType.getContext(), offset, alignedStrides));
  return alignedMemRefType;
}

VCastOp castTo(OpBuilder &builder, Location loc, Value src,
               hivm::RoundModeAttr roundMode, Type targetElemType,
               hivm::TypeFnAttr typeFnAttr) {
  // Create targetTensor
  Value targetTensor =
      createTmpBufferOrTensorWithTargetType(builder, loc, src, targetElemType);

  // cast src to targtElemType
  TypeRange resultTypeRange;
  if (llvm::isa<TensorType>(targetTensor.getType())) {
    assert(targetTensor.getDefiningOp<tensor::EmptyOp>() &&
           "definingOp must be tensor::EmptyOp!");
    auto defOp = targetTensor.getDefiningOp<tensor::EmptyOp>();
    resultTypeRange = TypeRange(defOp.getODSResults(0));
  } else if (isa<MemRefType>(src.getType())) {
    resultTypeRange = TypeRange({});
  } else {
    llvm::report_fatal_error(
        "Cast src is neither in tensor type nor in memref type");
    return nullptr;
  }
  mlir::hivm::VCastOp VCastOp = builder.create<hivm::VCastOp>(
      loc, resultTypeRange, src, targetTensor, roundMode, typeFnAttr);
  return VCastOp;
}

std::pair<bool, bool> analyzeCoreTypes(Block *block) {
  bool hasC = false, hasV = false;
  if (!block || block->empty()) {
    LDBG("Empty block or nullptr");
    return {hasC, hasV};
  }
  for (Operation &op : *block) {
    auto coreType = mlir::hivm::detail::queryCoreTypeHelper(&op);
    if (coreType.has_value()) {
      if (coreType.value() == TCoreType::CUBE)
        hasC = true;
      else if (coreType.value() == TCoreType::VECTOR)
        hasV = true;
    }
    if (op.getNumRegions() > 0) {
      for (Region &region : op.getRegions()) {
        for (Block &nestedBlock : region) {
          auto [nestedHasC, nestedHasV] = analyzeCoreTypes(&nestedBlock);
          hasC = hasC || nestedHasC;
          hasV = hasV || nestedHasV;
        }
      }
    }
  }
  return {hasC, hasV};
}

bool hasOnlySplittableRegions(Block *block) {
  if (!block)
    return true;
  for (Operation &op : *block) {
    if (op.getNumRegions() == 0)
      continue;
    if (isa<scf::IfOp>(&op)) {
      for (Region &region : op.getRegions()) {
        for (Block &nestedBlock : region) {
          if (!hasOnlySplittableRegions(&nestedBlock))
            return false;
        }
      }
      continue;
    }
    // Non-scf.if region ops (scf.for, scf.while, ...) are allowed only if
    // their body is uniform-core. WorklistBuilder treats such ops atomically
    // via pipeline.cubeonly / pipeline.veconly annotations. Mixed-core region
    // ops need a different transformation (hoisting / unrolling) first.
    bool hasC = false, hasV = false;
    for (Region &region : op.getRegions()) {
      for (Block &nestedBlock : region) {
        auto [nc, nv] = analyzeCoreTypes(&nestedBlock);
        hasC = hasC || nc;
        hasV = hasV || nv;
      }
    }
    if (hasC && hasV) {
      return false;
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Termination Check
//===----------------------------------------------------------------------===//
bool needsSplit(scf::IfOp ifOp) {
  if (!hasOnlySplittableRegions(ifOp.thenBlock()) ||
      !hasOnlySplittableRegions(ifOp.elseBlock())) {
    return false;
  }

  auto [thenHasC, thenHasV] = analyzeCoreTypes(ifOp.thenBlock());
  auto [elseHasC, elseHasV] = ifOp.getElseRegion().empty()
                                  ? std::pair<bool, bool>{false, false}
                                  : analyzeCoreTypes(ifOp.elseBlock());

  if ((thenHasC && thenHasV) || (elseHasC && elseHasV)) {
    return true;
  }

  if ((thenHasC && elseHasV) || (thenHasV && elseHasC)) {
    return true;
  }

  return false;
}

namespace util {
bool isIdentityCollapse(ArrayRef<ReassociationIndices> reassociations) {
  return llvm::all_of(reassociations,
                      [](const ReassociationIndices &indiceGroup) {
                        return indiceGroup.size() <= 1;
                      });
}

bool isTransposeWithLastAxis(ArrayRef<int64_t> permutation) {
  assert(!permutation.empty() && "permutation shouldn't be empty.");
  int64_t idx = static_cast<int64_t>(permutation.size()) - 1;
  return idx != permutation[idx];
}

SmallVector<int64_t> getTransposeAxes(ArrayRef<int64_t> permutation) {
  SmallVector<int64_t> transposeAxes;
  for (int64_t idx : permutation) {
    if (idx != permutation[idx]) {
      transposeAxes.push_back(idx);
    }
  }
  return transposeAxes;
}

bool isTransposeAdjacentAxes(SmallVector<int64_t> transposeAxes) {
  assert(!transposeAxes.empty() && "transposeAxes shouldn't be empty.");
  assert(transposeAxes.size() == 2 &&
         "Vtranspose only support two axes transpose.");
  return std::abs(transposeAxes[0] - transposeAxes[1]) == 1;
}

FailureOr<std::string> stringfyConstantIntOpValue(Value value) {
  std::stringstream s;
  auto constantOp = dyn_cast<arith::ConstantOp>(value.getDefiningOp());
  if (constantOp == nullptr) {
    return failure();
  }
  Attribute constantAttr =
      llvm::dyn_cast_if_present<Attribute>(constantOp.getValue());
  auto constantInt = dyn_cast_or_null<IntegerAttr>(constantAttr);
  if (constantInt.getType().isInteger()) {
    s << "_" << std::to_string(constantInt.getInt());
    return s.str();
  }
  return failure();
}

static bool shouldMapToUnsigned(IntegerType::SignednessSemantics val,
                                hivm::TypeFn casting) {
  if (hivm::TypeFn::cast_unsigned == casting)
    return true;

  switch (val) {
  case IntegerType::Signless:
  case IntegerType::Signed:
    return false;
  case IntegerType::Unsigned:
    return true;
  }
  llvm::report_fatal_error("Unexpected IntegerType::SignednessSemantics");
}

std::string getTypeName(Location loc, Type type, hivm::TypeFn casting) {
  std::string unknown = "UNKNOWN";
  if (auto iType = dyn_cast<IntegerType>(type)) {
    switch (BitWidth(iType.getWidth())) {
    case BitWidth::B1:
      return "bool";
    case BitWidth::B4:
    case BitWidth::B8:
    case BitWidth::B16:
    case BitWidth::B32:
    case BitWidth::B64:
      if (shouldMapToUnsigned(iType.getSignedness(), casting))
        return "uint" + std::to_string(iType.getWidth()) + "_t";
      else
        return "int" + std::to_string(iType.getWidth()) + "_t";
    }
  }
  if (auto fType = dyn_cast<FloatType>(type)) {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
    if (isa<HiFloat8Type>(fType))
      return "hifloat8_t";
#endif
    if (isa<Float8E4M3FNType>(fType))
      return "float8_e4m3_t";
    if (isa<Float8E5M2Type>(fType))
      return "float8_e5m2_t";
    switch (BitWidth(fType.getWidth())) {
    case BitWidth::B16:
      if (fType.isF16()) {
        return "half";
      } else if (fType.isBF16()) {
        return "bfloat16_t";
      } else {
        emitError(loc, "unrecognized float type: ") << type;
        return unknown;
      }
    case BitWidth::B32:
      return "float";
    case BitWidth::B64:
      return "double";
    default:
      emitError(loc, "unrecognized float type: ") << type;
      return unknown;
    }
  }
  emitError(loc, "unsupported type: ") << type;
  return unknown;
}

static LogicalResult getCastSrcUnAlignSizeInfo(
    Value src, SmallVector<int64_t> castAlignDims, int64_t bytesFactor,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList) {
  // get alignment bytes
  ShapedType srcType = cast<ShapedType>(src.getType());
  auto maybeHwAlignBytes = getHWAlignBytes(srcType);
  if (!maybeHwAlignBytes.has_value()) {
    return failure();
  }

  // collect unalign info of src if cast src dims are not aligned.
  auto hwAlignBytes = maybeHwAlignBytes.value();
  auto elemTypeBytes = getElementTypeOrSelf(srcType).getIntOrFloatBitWidth() /
                       mlir::utils::INTR_BITS_PER_BYTE;
#ifndef NDEBUG
  const int b16InByte = 2;
  const int b32InByte = 4;
  assert((elemTypeBytes == b16InByte || elemTypeBytes == b32InByte) &&
         "Src only supports b32/b16 in cast overflow.");
#endif
  auto shape = cast<ShapedType>(src.getType()).getShape();
  int64_t numElemPerBlock = mlir::utils::INTR_BYTES_PER_BLOCK / elemTypeBytes;
  int64_t numElemPerBlockForDst = numElemPerBlock * bytesFactor;
  int64_t rank = srcType.getRank();
  // For example (a, b)strides<n1, 1>*i32 cast to (a, b)strides<n2, 1>*i8:
  // 1. (a, b)strides<n1, 1>*i32 view as (a, b*4)strides<n1*4, 1>*i8
  // 2. i8 transpose: Used to separate the high and low bits of int32, make sure
  //    the shape of tranpose is 32*32 aligned.
  // 3. i8 copyubtoub: Take out the lower 8 bits.
  // 4. i8 transpose: Transpose back to get the final cast result, make sure the
  //    shape of tranpose is 32*32 aligned.
  // 5. When n2 is aligned with multiple blocks, need to add another copyubtoub
  //    to adjust it to the target stride.
  if (rank == 1) {
    // The 1D scene is quite special and needs to be converted into a
    // corresponding 2D scene to implement.
    if (!ShapedType::isDynamic(shape[0]) && shape[0] <= numElemPerBlockForDst) {
      hwAlignBytes = static_cast<unsigned>(
          CEIL_FACTOR(shape[0] * bytesFactor, numElemPerBlockForDst) *
          numElemPerBlockForDst);
    } else {
      hwAlignBytes = static_cast<unsigned>(numElemPerBlockForDst *
                                           numElemPerBlockForDst * bytesFactor);
    }
    if (ShapedType::isDynamic(shape[0]) ||
        (shape[0] * elemTypeBytes) % hwAlignBytes != 0) {
      auto srcAlignInfo = std::make_unique<OperAlignInfo>(src, 0, hwAlignBytes);
      operAlignInfoList->push_back(std::move(srcAlignInfo));
    }
  } else {
#ifndef NDEBUG
    const int supportedCastAlignDimSize = 2;
    assert(castAlignDims.size() == supportedCastAlignDimSize &&
           "When cast rank >= 2, castAlignDims size must be equal to 2");
#endif
    // Align the second axis in castAlignDims.
    if (ShapedType::isDynamic(shape[castAlignDims[1]]) ||
        (shape[castAlignDims[1]] * elemTypeBytes) % hwAlignBytes != 0) {
      auto srcAlignInfo =
          std::make_unique<OperAlignInfo>(src, castAlignDims[1], hwAlignBytes);
      operAlignInfoList->push_back(std::move(srcAlignInfo));
    }
    // Align the first axis in castAlignDims.
    hwAlignBytes = static_cast<unsigned>(numElemPerBlockForDst * bytesFactor);
    if (ShapedType::isDynamic(shape[castAlignDims[0]]) ||
        (static_cast<uint64_t>(shape[castAlignDims[0]]) * elemTypeBytes) %
                hwAlignBytes !=
            0) {
      auto srcAlignInfo =
          std::make_unique<OperAlignInfo>(src, castAlignDims[0], hwAlignBytes);
      operAlignInfoList->push_back(std::move(srcAlignInfo));
    }
  }
  return success();
}

static LogicalResult getCastDstUnAlignSizeInfo(
    Value dst, SmallVector<int64_t> castAlignDims,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList) {
  // get alignment bytes
  ShapedType dstType = cast<ShapedType>(dst.getType());
  auto maybeHwAlignBytes = getHWAlignBytes(dstType);
  if (!maybeHwAlignBytes.has_value()) {
    return failure();
  }

  // collect unalign info of dst if cast dst dims are not aligned
  auto hwAlignBytes = maybeHwAlignBytes.value();
  auto elemTypeBytes = getElementTypeOrSelf(dstType).getIntOrFloatBitWidth() /
                       mlir::utils::INTR_BITS_PER_BYTE;
  assert(elemTypeBytes == 1 && "Dst only supports b8 in cast overflow.");
  auto shape = cast<ShapedType>(dst.getType()).getShape();
  uint64_t numElemPerBlock = mlir::utils::INTR_BYTES_PER_BLOCK / elemTypeBytes;
  int64_t rank = dstType.getRank();
  // For example (a, b)strides<n1, 1>*i32 cast to (a, b)strides<n2, 1>*i8:
  // 1. (a, b)strides<n1, 1>*i32 view as (a, b*4)strides<n1*4, 1>*i8
  // 2. i8 transpose: Used to separate the high and low bits of int32, make sure
  //    the shape of tranpose is 32*32 aligned.
  // 3. i8 copyubtoub: Take out the lower 8 bits.
  // 4. i8 transpose: Transpose back to get the final cast result, make sure the
  //    shape of tranpose is 32*32 aligned.
  // 5. When n2 is aligned with multiple blocks, need to add another copyubtoub
  //    to adjust it to the target stride.
  if (rank == 1) {
    // The 1D scene is quite special and needs to be converted into a
    // corresponding 2D scene to implement.
    hwAlignBytes = numElemPerBlock * numElemPerBlock;
  }
  for (auto checkDim : castAlignDims) {
    if (ShapedType::isDynamic(shape[checkDim]) ||
        (static_cast<uint64_t>(shape[checkDim]) * elemTypeBytes) %
                hwAlignBytes !=
            0) {
      auto dstAlignInfo =
          std::make_unique<OperAlignInfo>(dst, checkDim, hwAlignBytes);
      operAlignInfoList->push_back(std::move(dstAlignInfo));
    }
  }
  return success();
}

static void collectOpAlignInfo(
    Operation *op, SmallVector<int64_t> checkDims,
    llvm::SmallDenseMap<Value, uint32_t> *alignBytes,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList,
    bool skipUnitDim = false) {
  assert(alignBytes != nullptr);
  for (auto oper : op->getOperands()) {
    auto elemTypeBytes = getElementTypeOrSelf(oper).getIntOrFloatBitWidth() / 8;
    auto shape = cast<ShapedType>(oper.getType()).getShape();
    for (auto checkDim : checkDims) {
      assert(checkDim >= 0 && checkDim < static_cast<int64_t>(shape.size()));
      assert((*alignBytes)[oper] != 0);
      if (skipUnitDim && !ShapedType::isDynamic(shape[checkDim]) &&
          shape[checkDim] == 1) {
        continue;
      }
      if (ShapedType::isDynamic(shape[checkDim]) ||
          (shape[checkDim] * elemTypeBytes) % (*alignBytes)[oper] != 0) {
        auto operAlignInfo = std::make_unique<OperAlignInfo>(
            oper, checkDim, (*alignBytes)[oper]);
        operAlignInfoList->push_back(std::move(operAlignInfo));
      }
    }
  }
}

LogicalResult getUnAlignSizeInfo(
    VCastOp op,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList) {
  auto srcType = cast<ShapedType>(op.getSrc()[0].getType());
  auto dstType = cast<ShapedType>(op.getDst()[0].getType());
  auto srcElemTypeBytes =
      getElementTypeOrSelf(srcType).getIntOrFloatBitWidth() /
      mlir::utils::INTR_BITS_PER_BYTE;
  auto dstElemTypeBytes =
      getElementTypeOrSelf(dstType).getIntOrFloatBitWidth() /
      mlir::utils::INTR_BITS_PER_BYTE;
  auto bytesFactor = srcElemTypeBytes / dstElemTypeBytes;

  // Get the cast axis that needs to be aligned.
  SmallVector<int64_t> castAlignDims;
  int64_t rank = srcType.getRank();
  if (rank == 1) {
    castAlignDims.push_back(0);
  } else if (rank >= 2) {
    castAlignDims.push_back(rank - 2);
    castAlignDims.push_back(rank - 1);
  } else {
    llvm::report_fatal_error("cast op rank need lager than 0.");
  }

  // Get the unalign information of the axis corresponding to cast src.
  if (failed(getCastSrcUnAlignSizeInfo(op.getSrc()[0], castAlignDims,
                                       bytesFactor, operAlignInfoList))) {
    return failure();
  }
  // Get the unalign information of the axis corresponding to cast dst.
  if (failed(getCastDstUnAlignSizeInfo(op.getDst()[0], castAlignDims,
                                       operAlignInfoList))) {
    return failure();
  }
  return success();
}

LogicalResult getUnAlignSizeInfo(
    VTransposeOp op,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList,
    bool skipUnitDim) {
  // get alignment bytes
  auto srcType = op.getSrc().getType();
  auto maybeHwAlignBytes = getHWAlignBytes(srcType);
  if (!maybeHwAlignBytes.has_value()) {
    return failure();
  }

  // get transpose loop dims
  SmallVector<int64_t> transposeLoopDims;
  op.getTransposeLoopDims(transposeLoopDims);

  // collect unalign info of all operands if transpose dims are not aligned
  auto hwAlignBytes = maybeHwAlignBytes.value();
  llvm::SmallDenseMap<Value, uint32_t> operHwAlignBytes;
  for (auto oper : op->getOperands()) {
    operHwAlignBytes[oper] = hwAlignBytes;
  }
  collectOpAlignInfo(op.getOperation(), transposeLoopDims, &operHwAlignBytes,
                     operAlignInfoList, skipUnitDim);

  auto elemTypeBytes = getElementTypeOrSelf(srcType).getIntOrFloatBitWidth() /
                       mlir::utils::INTR_BITS_PER_BYTE;
  const int b32InByte = 4;
  if (elemTypeBytes != b32InByte) {
    return success();
  }

  // when it is B32 type, judge if there is one dim that is already double
  // aligned. if not, should choose one dim to do double alignment, e.g.
  // 8x16xf32 or 16x8xf32.
  auto srcShape = cast<ShapedType>(op.getSrc().getType()).getShape();
  bool isAlreadyDoubleAlign = false;
  for (auto transDim : transposeLoopDims) {
    if (ShapedType::isDynamic(srcShape[transDim])) {
      isAlreadyDoubleAlign = true;
      break;
    }
    if (skipUnitDim && srcShape[transDim] == 1) {
      continue;
    }
    auto alignedSrcDimBytes =
        CEIL_FACTOR(static_cast<uint64_t>(srcShape[transDim]) * elemTypeBytes,
                    hwAlignBytes);
    if (alignedSrcDimBytes % (hwAlignBytes * 2) == 0) {
      isAlreadyDoubleAlign = true;
    }
  }
  if (isAlreadyDoubleAlign) {
    return success();
  }

  // must choose double align dim from two transpose dims
  if (transposeLoopDims.size() != 2) {
    // For B32, do transpose decompose first
    return failure();
  }

  operAlignInfoList->clear();
  // choose transdim 0 as double align dim
  auto pushAlign = [skipUnitDim, operAlignInfoList](Value oper, int64_t dim,
                                                    uint32_t align) {
    auto shape = cast<ShapedType>(oper.getType()).getShape();
    if (skipUnitDim && !ShapedType::isDynamic(shape[dim]) && shape[dim] == 1) {
      return;
    }
    operAlignInfoList->push_back(
        std::make_unique<OperAlignInfo>(oper, dim, align));
  };
  pushAlign(op.getSrc(), transposeLoopDims[0], hwAlignBytes);
  pushAlign(op.getSrc(), transposeLoopDims[1], hwAlignBytes * 2);
  pushAlign(op.getDst(), transposeLoopDims[0], hwAlignBytes * 2);
  pushAlign(op.getDst(), transposeLoopDims[1], hwAlignBytes);
  return success();
}

LogicalResult getUnAlignSizeInfo(
    VSortOp op,
    std::vector<std::unique_ptr<OperAlignInfo>> *operAlignInfoList) {
  // get alignment bytes
  ShapedType srcType = cast<ShapedType>(op.getSrc().getType());
  auto maybeHwAlignBytes = getHWAlignBytes(srcType);
  if (!maybeHwAlignBytes.has_value()) {
    return failure();
  }

  // Get the sort axis that needs to be aligned.
  SmallVector<int64_t> sortAlignDims;
  int64_t rank = srcType.getRank();
  sortAlignDims.push_back(rank - 1);

  llvm::SmallDenseMap<Value, uint32_t> operHwAlignBytes;
  for (auto oper : op->getOperands()) {
    ShapedType operType = cast<ShapedType>(oper.getType());
    auto elemTypeBytes =
        getElementTypeOrSelf(operType).getIntOrFloatBitWidth() / 8;
    unsigned int numElemPerBlock =
        mlir::utils::INTR_BYTES_PER_BLOCK / elemTypeBytes;
    operHwAlignBytes[oper] =
        maybeHwAlignBytes.value() * (VBITSORT_NUM_PER_REPEAT / numElemPerBlock);
  }
  collectOpAlignInfo(op.getOperation(), sortAlignDims, &operHwAlignBytes,
                     operAlignInfoList);
  return success();
}

uint32_t getHWAlignBytes(Attribute spaceAttr) {
  auto hivmSpace = dyn_cast<hivm::AddressSpaceAttr>(spaceAttr);
  assert(hivmSpace && "Empty address space attr");
  switch (hivmSpace.getAddressSpace()) {
  case hivm::AddressSpace::UB:
  case hivm::AddressSpace::L1:
    return hivm::util::BL;
  default:
    llvm::report_fatal_error("Unsupported address space");
  }
}

std::optional<uint32_t> getHWAlignBytes(Type t) {
  auto memrefType = dyn_cast<MemRefType>(t);
  if (!memrefType) {
    return std::nullopt;
  }
  auto hwAlignBytes = getHWAlignBytes(memrefType.getMemorySpace());
  return hwAlignBytes;
}

// New helper function to get the updated BaseMemRefType
BaseMemRefType getBaseMemRefTypeWithNewScope(BaseMemRefType type,
                                             AddressSpaceAttr targetMemScope) {
  if (auto memRefType = dyn_cast<MemRefType>(type)) {
    return MemRefType::Builder(memRefType).setMemorySpace(targetMemScope);
  } else if (auto unrankedMemRefType = dyn_cast<UnrankedMemRefType>(type)) {
    return UnrankedMemRefType::get(unrankedMemRefType.getElementType(),
                                   targetMemScope);
  }
  llvm::report_fatal_error("Unexpected BaseMemRefType");
  return type;
}

} // namespace util

namespace {
mlir::FailureOr<EventAttr> parseOptionalEventAttr(AsmParser &parser) {
  if (Attribute stripped = EventAttr::parse(parser, Type{}))
    return llvm::cast<EventAttr>(stripped);
  return failure();
}

std::optional<SyncEventSlotMacroSync>
tryParseMacroSyncKeyword(AsmParser &parser) {
  for (StringRef keyword : {"wait", "set", "internal"}) {
    if (succeeded(parser.parseOptionalKeyword(keyword)))
      return symbolizeSyncEventSlotMacroSync(keyword);
  }
  return std::nullopt;
}
} // namespace

Attribute SyncEventSlotAttr::parse(AsmParser &parser, Type) {
  PipeAttr setPipe;
  PipeAttr waitPipe;
  SyncEventSlotMacroSync macroSync = SyncEventSlotMacroSync::internal;
  EventAttr event;

  if (parser.parseLess())
    return {};

  if (auto parsedMacroSync = tryParseMacroSyncKeyword(parser)) {
    if (*parsedMacroSync != SyncEventSlotMacroSync::internal) {
      parser.emitError(parser.getCurrentLocation(),
                       "macro_sync without pipes is only supported for "
                       "`internal`");
      return {};
    }
    macroSync = *parsedMacroSync;
    if (parser.parseOptionalComma().succeeded()) {
      auto parsedEvent = parseOptionalEventAttr(parser);
      if (failed(parsedEvent))
        return {};
      event = *parsedEvent;
    }
    if (parser.parseGreater())
      return {};
    return SyncEventSlotAttr::get(parser.getContext(), setPipe, waitPipe,
                                  macroSync, event);
  }

  if (parser.parseAttribute(setPipe) || parser.parseComma() ||
      parser.parseAttribute(waitPipe))
    return {};

  if (parser.parseOptionalComma().succeeded()) {
    auto loc = parser.getCurrentLocation();
    if (auto parsedMacroSync = tryParseMacroSyncKeyword(parser)) {
      macroSync = *parsedMacroSync;
      if (parser.parseOptionalComma().succeeded()) {
        auto parsedEvent = parseOptionalEventAttr(parser);
        if (failed(parsedEvent))
          return {};
        event = *parsedEvent;
      }
    } else {
      auto parsedEvent = parseOptionalEventAttr(parser);
      if (failed(parsedEvent)) {
        parser.emitError(loc, "expected `wait`, `set`, `internal`, or an event "
                              "attribute");
        return {};
      }
      event = *parsedEvent;
    }
  }

  if (parser.parseGreater())
    return {};

  return SyncEventSlotAttr::get(parser.getContext(), setPipe, waitPipe,
                                macroSync, event);
}

void SyncEventSlotAttr::print(AsmPrinter &printer) const {
  printer << "<";
  if (!getSetPipe()) {
    printer << stringifySyncEventSlotMacroSync(getMacroSync());
  } else {
    printer << getSetPipe();
    printer << ", ";
    printer << getWaitPipe();
    if (getMacroSync() != SyncEventSlotMacroSync::internal)
      printer << ", " << stringifySyncEventSlotMacroSync(getMacroSync());
    else if (getEvent())
      printer << ", internal";
  }
  if (getEvent()) {
    printer << ", ";
    printer.printStrippedAttrOrType(getEvent());
  }
  printer << ">";
}

} // namespace hivm
} // namespace mlir
