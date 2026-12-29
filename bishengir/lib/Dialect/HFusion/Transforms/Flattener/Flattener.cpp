//===- Flattener.cpp ------------------------------------------------------===//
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

#include "bishengir/Dialect/HFusion/Transforms/Flattener/Flattener.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Transforms/FlattenAttributes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/TensorView/IR/TensorViewDialect.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

using namespace mlir;
using namespace mlir::hfusion;
using namespace mlir::hfusion::reshape_utils;
using namespace mlir::tensor::reshape_utils;
using namespace mlir::utils::debugger;

#define DEBUG_TYPE "flattener"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace hfusion {
namespace detail {

// Flattener constructor
Flattener::Flattener(Operation *op,
                     mlir::detail::DimensionAnalyzerOptions options)
    : DimensionAnalyzer(op, options) {
  // Step 1: Initialize invariant, each operations has its connection with
  // arguments Thus we know which one to flatten, each dimension in the
  // argument is assigned With a certain number
  //
  // Each existing value, including the the ins (inputs), the outs (outputs),
  // the results can be represented as a tensor shape
  //
  // Tensor shapes of values can be inferred from the arguments,
  // thus we need to bfs for each arguments, its relationships with all values
  //
  // For example args:
  //
  //
  // argname: arg0      arg1     arg2
  // shape:   [7x6xf32]_[5xf32 ]_[8x7x6x9xf32]_
  // index:    0 1     2 3      4 5 6 7 8     9
  //
  // arg0 -> [0, 1]
  // arg1 -> [3]
  // arg2 -> [5, 6, 7, 8]
  // op1  -> [6, 7]
  // op2  -> [0, 1]
  //
  // if there is
  // op1 -> reduce arg2 -> [6, 7]
  // op2 -> add(arg0, op1);
  //
  // thus [0, 1] == [6, 7] will be a gang
  //
  // thus we're representing each shape element with a union find
  // equivalentDsu_, equivalentDsu_.join(0, 6) later will be run
  //
  // equivalentDsu_ however represents the segments of joined segments
  // in this case, there are 4, op2 can inherit either from arg0 or op1
  // every reduce and broadcast will create new segments representation
  //
  // for large shapes can actually use set data structures, to store
  // continuous segments but might be overkill

  // Disable tensor.dim binding to avoid strict flattening inter region
  // e.g: Region A has <?xf32>
  // Region B has <20x?x32xf32>
  // Binding both question mark would cause region B to not bind at all
  bindUsingTensorDim = false;
}

void Flattener::initializeStructures() {
  DimensionAnalyzer::initializeStructures();
  // A scope's result is a new shape source outside its region. Register it
  // before traversal so indexed users can recover its dynamic dimensions.
  op_->walk([this](scope::ScopeOp scopeOp) {
    for (auto [yielded, result] :
         llvm::zip_equal(scopeOp.getBody()->getTerminator()->getOperands(),
                         scopeOp.getResults())) {
      if (!isa<RankedTensorType, MemRefType>(result.getType()))
        continue;
      scopeBoundaryValues.append({yielded, result});
      if (isAllowedType(result.getType()))
        processArgument(result);
    }
  });
}

LogicalResult Flattener::flatten(bool multiDynamicShape) {
  // Check if tensor::ExpandShapeOp exists in the function
  auto result = initialize();
  if (failed(result))
    return success();
  auto preserveRank = [this](Value value, bool createRef = false) {
    auto type = dyn_cast<ShapedType>(value.getType());
    if (!type || !type.hasRank())
      return;
    // Region arguments and while results need local bookkeeping for slices.
    // Do not register arbitrary producers outside the analyzed graph.
    if (createRef || isa<BlockArgument>(value) ||
        value.getDefiningOp<scf::WhileOp>())
      createDummyRefIfNotExist({value});
    updatePreviousType(value);
    // Preserve existing analysis boundaries without making an untracked
    // producer eligible for rewriting merely because it feeds a loop.
    if (!hasCollapseGroup(value))
      return;
    auto dimensions = getValueDimIndices(value);
    for (size_t i = 1; i < dimensions.size(); ++i)
      disconnect(dimensions[i - 1], dimensions[i]);
  };
  // While regions have separate before/after signatures. Until their type
  // rewriting is supported, retain ranks at every edge of the loop while
  // allowing operations inside the regions to flatten independently.
  op_->walk([&preserveRank](scf::WhileOp loop) {
    for (Value value : loop.getOperands())
      preserveRank(value);
    for (Value value : loop.getResults())
      preserveRank(value);
    for (Region &region : loop->getRegions()) {
      for (Block &block : region) {
        for (Value value : block.getArguments())
          preserveRank(value);
        for (Value value : block.getTerminator()->getOperands())
          preserveRank(value);
      }
    }
  });
  // As with scf.while, preserve ranks at the region boundary so the region
  // signature stays valid. For scope.scope, this means pinning each
  // scope.return operand and its corresponding scope result. Independent
  // operations in the body can still flatten.
  for (Value value : scopeBoundaryValues)
    preserveRank(value);
  // TensorView tile axes and broadcast/span load axes retain their logical
  // ranks. Disconnect both load operands before propagating collapse
  // constraints, so producers (including memory_space_cast) cannot collapse
  // only the source. Unrelated dimension groups remain available for
  // flattening.
  op_->walk([this, &preserveRank](Operation *op) {
    auto loadOp = dyn_cast<hivm::LoadOp>(op);
    bool preserveLoadRank =
        options.registerBased && loadOp &&
        (loadOp.getBroadcastAxesAttr() || loadOp.isSpanPaddedLoad());
    if (!isa<tv::ViewLoadOp, tv::ViewStoreOp>(op) && !preserveLoadRank)
      return;
    for (Value value :
         llvm::concat<Value>(op->getOperands(), op->getResults())) {
      preserveRank(value, /*createRef=*/true);
    }
  });
  for (const auto &ref : dimIndices_) {
    markBroken(ref);
  }
  dumpIsConnected();
  propagateBroken();
  dumpIsConnected();
  if (!multiDynamicShape) {
    breakDynamicShapes();
    dumpIsConnected();
    propagateBroken();
    dumpIsConnected();
  }
  const auto i1CollapseBarriers = analyzeI1CollapseBarriers();
  applyI1CollapseBarriers(i1CollapseBarriers);
  propagateBroken();
  dumpIsConnected();
  // Other users can introduce source boundaries after a slice was visited.
  // Propagate these constraints to a fixed point before rebuilding any IR.
  bool changed;
  do {
    auto previous = isConnected_;
    propagateBroken();
    op_->walk([&](Operation *op) {
      if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op))
        propagateSliceBoundaries(slice.getSource(), slice.getResult(),
                                 slice.getDroppedDims());
      else if (auto slice = dyn_cast<tensor::InsertSliceOp>(op))
        propagateSliceBoundaries(slice.getResult(), slice.getSource(),
                                 slice.getDroppedDims());
      else if (auto slice = dyn_cast<memref::SubViewOp>(op))
        propagateSliceBoundaries(slice.getSource(), slice.getResult(),
                                 slice.getDroppedDims());
    });
    changed = llvm::any_of(llvm::zip(previous, isConnected_), [](auto pair) {
      const auto &[before, after] = pair;
      return before.leftConnected != after.leftConnected ||
             before.rightConnected != after.rightConnected;
    });
  } while (changed);
  adjustOperations();
  return success();
}

namespace {

bool isI1SelectMask(Value value) {
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    auto select = dyn_cast<hfusion::SelectOp>(user);
    return select && select.getNumOperands() > 0 &&
           select.getOperand(0) == value;
  });
}

bool isCallOrReturnOperand(Value value) {
  return llvm::any_of(value.getUsers(), [](Operation *user) {
    return isa<func::CallOp, func::ReturnOp>(user);
  });
}

bool isOutlinedPrivateFunctionArg(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return false;
  auto func = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  if (!func || !func.isPrivate())
    return false;
  // Write-only destinations stay eligible for flattening; read uses need the
  // row boundary.
  return llvm::any_of(arg.getUses(), [](OpOperand &use) -> bool {
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner()))
      return dps.isDpsInput(&use);
    return true;
  });
}

bool isInsidePrivateFunction(Value value) {
  Operation *owner = value.getDefiningOp();
  if (!owner)
    owner = cast<BlockArgument>(value).getOwner()->getParentOp();
  auto func = dyn_cast<func::FuncOp>(owner);
  if (!func)
    func = owner->getParentOfType<func::FuncOp>();
  return func && func.isPrivate();
}

bool mergesNonUnitI1Dims(ArrayRef<int64_t> shape) {
  // A rank reduction with at most one non-unit dimension does not merge
  // distinct sub-byte rows.
  bool hasNonUnitDim = false;
  for (int64_t dim : shape) {
    if (ShapedType::isDynamic(dim) || dim != 1) {
      if (hasNonUnitDim)
        return true;
      hasNonUnitDim = true;
    }
  }
  return false;
}

bool isByteAlignedI1InnerDim(ArrayRef<int64_t> shape) {
  int64_t innerAxis = shape.back();
  return !ShapedType::isDynamic(innerAxis) &&
         innerAxis % utils::kBitsToByte == 0;
}

} // namespace

bool Flattener::canFlattenI1ToFlat(ShapedType type, ArrayRef<int64_t> dims,
                                   const CollapseGroup &groups) const {
  if (groups.size() != 1 || !type.hasStaticShape())
    return false;
  // Static single-group collapse is safe when no axis has HasMutation:
  // pure elementwise i1 masks lower to predicate registers, not UB buffers.
  return llvm::none_of(dims, [&](int64_t dim) {
    return isConnected_[dim].elementKind == ElementKind::HasMutation;
  });
}

SmallVector<Flattener::I1CollapseBarrier>
Flattener::analyzeI1CollapseBarriers() {
  SmallVector<I1CollapseBarrier> barriers;
  if (!options.registerBased)
    return barriers;

  for (const auto &valAndIdx : valueToDimIndicesIndex_) {
    Value val = valAndIdx.first;
    auto shapedTy = dyn_cast<ShapedType>(val.getType());
    if (!shapedTy || !shapedTy.hasRank() ||
        !shapedTy.getElementType().isInteger(1))
      continue;

    const auto args = getValueDimIndices(val);
    ArrayRef<int64_t> shape = shapedTy.getShape();
    if (args.size() < 2 || shape.size() != args.size())
      continue;

    auto addInnermostBarrier = [&]() {
      barriers.emplace_back(args[args.size() - 2], args.back());
    };

    const bool hasCollapse = hasCollapseGroup(val);
    const CollapseGroup groups =
        hasCollapse ? getCollapseGroup(val) : CollapseGroup{};
    const bool fullCollapse = hasCollapse && groups.size() == 1;

    if (fullCollapse && llvm::any_of(val.getUsers(), [](Operation *user) {
          return user->hasAttrOfType<UnitAttr>(kPreventFullI1CollapseAttr);
        }))
      addInnermostBarrier();

    if (isByteAlignedI1InnerDim(shape))
      continue;

    if (isCallOrReturnOperand(val)) {
      for (size_t j = 1; j < args.size(); ++j)
        barriers.emplace_back(args[j - 1], args[j]);
      continue;
    }

    const bool localSelectMask = isI1SelectMask(val);
    const bool outlinedArg = isOutlinedPrivateFunctionArg(val);
    if (!localSelectMask && !outlinedArg)
      continue;
    if (!mergesNonUnitI1Dims(shape))
      continue;
    if (groups.empty() || groups.back().size() <= 1)
      continue;

    // Local select masks keep the innermost boundary for a complete 1D
    // collapse with mutated axes or inside an outlined private function;
    // partial collapse keeps its remaining boundary intact. Outlined function
    // arguments always keep the innermost row boundary.
    if (localSelectMask && !outlinedArg &&
        (groups.size() != 1 || (!isInsidePrivateFunction(val) &&
                                canFlattenI1ToFlat(shapedTy, args, groups))))
      continue;

    addInnermostBarrier();
  }
  return barriers;
}

void Flattener::applyI1CollapseBarriers(ArrayRef<I1CollapseBarrier> barriers) {
  for (auto [left, right] : barriers)
    disconnect(left, right);
}

/// This is marking broken based on shape inference
void Flattener::markBroken(const DimensionIndex &args) {
  int argSize = static_cast<int64_t>(args.size());
  for (int i = 0; i < argSize; ++i) {
    if ((i == 0 && !options.registerBased) ||
        (i > 0 && args[i - 1] != args[i] - 1)) {
      LLVM_DEBUG(llvm::dbgs() << "left of " << args[i] << " is disconnected\n");
      isConnected_[args[i]].leftConnected = false;
      if (i >= 1)
        isConnected_[args[i - 1]].rightConnected = false;
      if (args[i] >= 1)
        isConnected_[args[i] - 1].rightConnected = false;
    }
    if ((i + 1 == static_cast<int>(args.size()) && !options.registerBased) ||
        (i + 1 < static_cast<int>(args.size()) && args[i + 1] != args[i] + 1)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "right of " << args[i] << " is disconnected\n");
      isConnected_[args[i]].rightConnected = false;
      if (i + 1 < static_cast<int>(args.size()))
        isConnected_[args[i + 1]].leftConnected = false;
      if (args[i] + 1 < static_cast<int>(isConnected_.size()))
        isConnected_[args[i] + 1].leftConnected = false;
    }
  }
}

bool Flattener::computeMutation(int pos, int dir) const {
  LDBG("Computing mutation " << pos << " " << dir);
  bool canConnect = true;
  while (pos + dir >= 0 && pos + dir < ssize_t(isConnected_.size())) {
    // H U | U .. U U N
    // It checks for barrier stop or changing stop, if changing stop, it
    // will be merged with other mutation If all unit until end of barrier,
    // then its safe
    bool canProceed = isConnected_[std::min(pos + dir, pos)].rightConnected &&
                      isConnected_[std::max(pos + dir, pos)].leftConnected;
    LDBG("Can proceed to " << pos << " " << pos + dir << " ?" << canProceed
                           << "Can proceed");
    if (!canProceed)
      break;
    if (isConnected_[pos + dir].elementKind != ElementKind::Unit) {
      LDBG(pos + dir << " is not unit "
                     << static_cast<int64_t>(
                            isConnected_[pos + dir].elementKind));
      canConnect = false;
      break;
    }
    pos += dir;
  }
  LDBG("Ok can connect ? " << canConnect);
  return canConnect;
}

// Step 4: Propagate broken nodes
void Flattener::propagateBroken() {
  propagateConnection();
  spreadConnection();
  // Attack all left and right
  for (int i = 0; i < argumentTotalLength_; ++i) {
    int parent = structuralDsu_->find(i);
    if (parent != i)
      continue;
    if (isConnected_[i].elementKind != ElementKind::HasMutation)
      continue;
    if (!computeMutation(i, -1)) {
      disconnect(i - 1, i);
    }
    if (!computeMutation(i, 1)) {
      disconnect(i, i + 1);
    }
  }
  propagateConnection();
  spreadConnection();
}

// Step 4.5: Special case to handle dynamics
void Flattener::breakDynamicShapes() {
  BitVector computed(argumentTotalLength_);
  auto markComputed = [&computed, this](int pos) -> void {
    computed[structuralDsu_->find(pos)] = true;
  };

  int rightBoundary;
  for (int leftBoundary = 0; leftBoundary < argumentTotalLength_;
       leftBoundary = rightBoundary + 1) {
    markComputed(leftBoundary);
    LDBG("Found left boundary here " << leftBoundary);
    assert(leftBoundary == 0 || !isConnected(leftBoundary - 1, leftBoundary));
    SmallVector<int> dynamicPosition;
    auto getAndAddIfDynamic = [&dynamicPosition, this](int pos) -> void {
      auto currentParShapePair = equivalentDsu_->getMinParentAndShapePair(pos);
      if (ShapedType::isDynamic(currentParShapePair.second)) {
        dynamicPosition.push_back(pos);
      }
    };
    rightBoundary = leftBoundary;
    getAndAddIfDynamic(rightBoundary);
    while (rightBoundary + 1 < argumentTotalLength_ &&
           isConnected(rightBoundary, rightBoundary + 1)) {
      rightBoundary++;
      // Check rightBoundary, if you assert isComputed, it can be false
      // Consecutive segments might be part of another subsegment
      markComputed(rightBoundary);
      getAndAddIfDynamic(rightBoundary);
    }
    // Trying to flatten more than one dynamic dimension
    if (dynamicPosition.size() > 1) {
      LDBG("Trying to flatten more than one dynamic dimension");
      auto groupHasUnitDim = [this](int idx) -> bool {
        int root = structuralDsu_->find(idx);
        for (int j = 0; j < argumentTotalLength_; ++j) {
          if (structuralDsu_->find(j) != root)
            continue;
          auto [_, shape] = equivalentDsu_->getMinParentAndShapePair(j);
          if (shape == 1)
            return true;
        }
        return false;
      };
      for (size_t i = 1; i < dynamicPosition.size(); ++i) {
        int boundaryLeft = dynamicPosition[i] - 1;
        int boundaryRight = dynamicPosition[i];
        if (groupHasUnitDim(boundaryLeft) || groupHasUnitDim(boundaryRight)) {
          LDBG("Keep dynamic collapse between "
               << boundaryLeft << " and " << boundaryRight << " (unit bridge)");
          continue;
        }
        disconnect(boundaryLeft, boundaryRight);
      }
    }
  }
}

} // namespace detail
} // namespace hfusion
} // namespace mlir
