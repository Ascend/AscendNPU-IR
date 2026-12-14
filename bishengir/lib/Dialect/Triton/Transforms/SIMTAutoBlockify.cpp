//===- SIMTAutoBlockify.cpp ------------------------------------*- C++ -*-===//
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
//
// This pass blockify Triton SIMT kernels at TTIR level.
//
//   logical:         [0 ................................ logicalGridSize)
//   physical launch: [0 .... physicalCoreNum)
//
//   chunk = ceildiv(logicalGridSize, physicalCoreNum)
//   for linear in [hw_block_id * chunk,
//                  min((hw_block_id + 1) * chunk, logicalGridSize)):
//     (pidX, pidY, pidZ) = unflatten(linear, gridX, gridY)
//
// The hardware (linear) block id is sourced from `gpu.linear_block_id`, which
// lowers to `ascend_dpx::BlockIdxOp` and ultimately to the linear hardware
// block-id intrinsic. `tt.get_program_id x/y/z` are 3D indices and would NOT
// give the linear core id.
//
// The pass rewrites all `tt.get_program_id x/y/z` ops in the kernel.
// Grid metadata (`tt.get_num_programs`) stays intact for later lowering.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#define DEBUG_TYPE "simt-auto-blockify"

namespace bishengir {
namespace triton {
#define GEN_PASS_DEF_SIMTAUTOBLOCKIFY
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"
} // namespace triton
} // namespace bishengir

using namespace mlir;

namespace bishengir {
namespace triton {

namespace {

struct GridArgs {
  BlockArgument x;
  BlockArgument y;
  BlockArgument z;
};

struct LogicalProgramIds {
  Value x;
  Value y;
  Value z;
};

static FailureOr<BlockArgument> getGridArg(mlir::triton::FuncOp funcOp,
                                           gpu::MappingId mapping) {
  for (auto [idx, arg] : llvm::enumerate(funcOp.getArguments())) {
    auto dictAttr = funcOp.getArgAttrDict(idx);
    if (!dictAttr)
      continue;
    auto blockAttr = dyn_cast_or_null<gpu::GPUBlockMappingAttr>(
        dictAttr.get(gpu::GPUBlockMappingAttr::name));
    if (blockAttr && blockAttr.getBlock() == mapping)
      return arg;
  }
  return failure();
}

static FailureOr<int64_t> getPhysicalBlockNum(mlir::triton::FuncOp funcOp) {
  auto moduleOp = funcOp->getParentOfType<ModuleOp>();
  auto maybeSpecInterface = hacc::utils::getNPUTargetSpec(moduleOp);
  if (!maybeSpecInterface.has_value())
    return failure();

  auto specInterface = maybeSpecInterface.value();
  auto attr = specInterface.getSpecForIdentifierEnum(
      hacc::DeviceSpec::VECTOR_CORE_COUNT);
  auto intAttr = dyn_cast<IntegerAttr>(attr.getValue());
  if (!intAttr)
    return failure();
  return intAttr.getValue().getSExtValue();
}

static Value buildLogicalX(OpBuilder &builder, Location loc,
                           Value linearProgramId, Value gridX,
                           StringRef gridRemainderHelper) {
  if (gridRemainderHelper.empty())
    return builder.create<arith::RemUIOp>(loc, linearProgramId, gridX);

  Value belowGridX = builder.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ult, linearProgramId, gridX);
  auto xId = builder.create<scf::IfOp>(loc, TypeRange{builder.getI32Type()},
                                       belowGridX, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard insertion(builder);
    builder.setInsertionPointToStart(xId.thenBlock());
    builder.create<scf::YieldOp>(loc, linearProgramId);
    builder.setInsertionPointToStart(xId.elseBlock());
    // Outlining keeps the downstream scheduler from hoisting a divide onto
    // the direct path when every logical program already fits the X grid.
    auto call = builder.create<LLVM::CallOp>(
        loc, TypeRange{builder.getI32Type()}, gridRemainderHelper,
        ValueRange{linearProgramId, gridX});
    call->setAttr(mlir::hivm_regbaseintrins::kDavinciCallingConvAttrName,
                  mlir::hivm_regbaseintrins::SIMT_CallableAttr::get(
                      builder.getContext()));
    builder.create<scf::YieldOp>(loc, call.getResult());
  }
  return xId.getResult(0);
}

static LogicalProgramIds
buildLogicalProgramIds(OpBuilder &builder, Location locX, Location locY,
                       Location locZ, Value linearProgramId, GridArgs grid,
                       StringRef gridRemainderHelper) {
  // The x division is shared by the y and z indices, so attribute it to the
  // x-axis program id.
  Value divX = builder.create<arith::DivUIOp>(locX, linearProgramId, grid.x);
  return {
      buildLogicalX(builder, locX, linearProgramId, grid.x,
                    gridRemainderHelper),
      builder.create<arith::RemUIOp>(locY, divX, grid.y),
      builder.create<arith::DivUIOp>(locZ, divX, grid.y),
  };
}

struct SIMTAutoBlockifyPass
    : public impl::SIMTAutoBlockifyBase<SIMTAutoBlockifyPass> {
  SIMTAutoBlockifyPass(unsigned factor, StringRef gridRemainderHelper)
      : gridRemainderHelper(gridRemainderHelper.str()) {
    superBlockFactor = factor;
  }
  std::string gridRemainderHelper;
  void getDependentDialects(DialectRegistry &registry) const override {
    impl::SIMTAutoBlockifyBase<SIMTAutoBlockifyPass>::getDependentDialects(
        registry);
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    mlir::triton::FuncOp ttFunc = getOperation();

    unsigned factor = superBlockFactor;
    if (!llvm::isPowerOf2_32(factor)) {
      ttFunc.emitError("super-block-factor must be a power of 2 and >= 1, got ")
          << factor;
      return signalPassFailure();
    }

    // FIXME: Canonicalize the checking on entry functions.
    // Skip non-kernel functions.
    if (!ttFunc.isPublic() || !ttFunc.getResultTypes().empty())
      return;

    // Collect `tt.program_id`.
    SmallVector<mlir::triton::GetProgramIdOp> programIdOps;
    ttFunc.walk([&programIdOps](Operation *op) {
      if (auto getProgramId = dyn_cast<mlir::triton::GetProgramIdOp>(op))
        programIdOps.push_back(getProgramId);
    });
    // Skip if no program id is used.
    if (programIdOps.empty())
      return;

    // Collect the underlying hardware capability.
    auto maybePhysicalBlockNum = getPhysicalBlockNum(ttFunc);
    if (failed(maybePhysicalBlockNum)) {
      ttFunc.emitError("failed to infer physical vector core count for SIMT "
                       "auto blockify");
      return signalPassFailure();
    }

    // CALL gpu.thread_id x to calcullate warpid

    // The principle of super-blocking is that few blocks (SBF) are grouped
    // together as a super-block. The kernel is dispatched in the unit of
    // super-blocks instead of the original blocks. After that,
    // - `gpu.linearBlockId` is the super-block id;
    // - the super-block has SBF * num-warps warps.
    // To recover the original block id and original warp id, need to
    // - real block id is `gpu.linearBlockId` * SBF + (warpId % SBF)
    // - real warp i is (warpId / SBF)
    // In other world, low SBF bits of the warp id are taken out as the low
    // bits of the block id.
    // However, warp Id has no dedicated register and needs to be calculated as
    // (tid.x / WARP) supposing the block is 1-D only.
    //
    // In summary,
    //
    // warpId = tid.x / WARP;
    // blockId = gpu.linearBlockId;
    // newBlockId = blockId * SBF + (warp % SBF);
    // newWarpId = warpId / SBF;
    // tid.x = newWarpId * WARP + laneId;

    // Collect grid dims.
    auto gridX = getGridArg(ttFunc, gpu::MappingId::DimX);
    auto gridY = getGridArg(ttFunc, gpu::MappingId::DimY);
    auto gridZ = getGridArg(ttFunc, gpu::MappingId::DimZ);
    if (failed(gridX) || failed(gridY) || failed(gridZ)) {
      ttFunc.emitError("failed to get grid args for SIMT auto blockify");
      return signalPassFailure();
    }
    GridArgs grid = {gridX.value(), gridY.value(), gridZ.value()};

    bool originalFuncHasOneBlock = ttFunc.getBody().hasOneBlock();

    Block *entryBlock = &ttFunc.getBody().front();
    // Split the entry block so that
    // - 'entryBlock' is the new entry block where the prologue code is
    //   populated, and
    // - 'bodyBlock' is the beginning of the original function body.
    auto *bodyBlock = entryBlock->splitBlock(entryBlock->begin());

    // Generate the prologue to prepare the loop over blocks.
    // Attribute it to the `tt.program_id` op that this loop replaces
    // (preferring the X axis), so that the generated bounds computation keeps
    // a real source line instead of falling back to the function definition
    // line.
    Location loc = programIdOps.front().getLoc();
    for (auto pidOp : programIdOps)
      if (pidOp.getAxis() == mlir::triton::ProgramIDDim::X) {
        loc = pidOp.getLoc();
        break;
      }
    // The loop bound computation below is pure blockify scaffolding with no
    // corresponding source construct, so it deliberately carries no source
    // location. Emitting a real line for it would make the debugger stop on
    // user lines (e.g. the program_id line) in the middle of unrelated code
    // once the backend interleaves the scalar chains.
    Location scaffoldLoc = UnknownLoc::get(ttFunc.getContext());
    OpBuilder builder(entryBlock, entryBlock->begin());

    Value yz = builder.create<arith::MulIOp>(scaffoldLoc, grid.y, grid.z);
    Value logicalBlockNums =
        builder.create<arith::MulIOp>(scaffoldLoc, grid.x, yz);
    Value linearHwBlockIdx = builder.create<gpu::LinearBlockIdOp>(scaffoldLoc);
    Value blockIdx = builder.create<arith::IndexCastOp>(
        scaffoldLoc, builder.getI32Type(), linearHwBlockIdx);
    Value physicalBlockNum = builder.create<arith::ConstantIntOp>(
        scaffoldLoc, *maybePhysicalBlockNum, 32);
    Value chunk = builder.create<arith::CeilDivUIOp>(
        scaffoldLoc, logicalBlockNums, physicalBlockNum);
    Value lowerBound =
        builder.create<arith::MulIOp>(scaffoldLoc, blockIdx, chunk);
    Value end = builder.create<arith::AddIOp>(scaffoldLoc, lowerBound, chunk);
    Value upperBound =
        builder.create<arith::MinUIOp>(scaffoldLoc, end, logicalBlockNums);
    Value one = builder.create<arith::ConstantIntOp>(scaffoldLoc, 1, 32);

    // Create the loop over blocks.
    // scf.for LinearIdx = blockIdx * chunk
    //          to min((blockIdx + 1) * chunk, logicalBlocks), step 1
    auto forOp =
        builder.create<scf::ForOp>(scaffoldLoc, lowerBound, upperBound, one);
    // Create the final `tt.return` following that loop.
    builder.create<mlir::triton::ReturnOp>(scaffoldLoc);

    // Transfer the function body as the loop body.
    if (originalFuncHasOneBlock) {
      assert(std::next(Region::iterator(bodyBlock)) == ttFunc.getBody().end() &&
             "If there's only one block, the original block must be the last "
             "one!");
      // Now transfer original operations into the new body block.
      auto *newBodyBlock = forOp.getBody();
      newBodyBlock->getOperations().splice(newBodyBlock->begin(),
                                           bodyBlock->getOperations());
      bodyBlock->erase();
    } else {
      // Create 'scf.execute_region' op to hold the function body with
      // multiple blocks.
      OpBuilder b(forOp.getBody(), forOp.getBody()->begin());
      auto execRegionOp =
          b.create<scf::ExecuteRegionOp>(forOp.getLoc(), TypeRange{});
      auto &newBodyRegion = execRegionOp.getRegion();
      // Now transfer original blocks into the new body region.
      auto &bodyRegion = ttFunc.getBody();
      newBodyRegion.getBlocks().splice(
          newBodyRegion.begin(), bodyRegion.getBlocks(),
          Region::iterator(bodyBlock), bodyRegion.end());
    }

    // Start the replacement of `tt.program_id` and `tt.return` in that loop
    // body.
    Value linearProgramId = forOp.getInductionVar();
    builder.setInsertionPointAfterValue(linearProgramId);

    // Check if the super-blocking is enabled.
    if (factor > 1) {
      Value iv = forOp.getInductionVar();

      // Prepare constants.
      builder.setInsertionPoint(forOp);
      Value factorValue =
          builder.create<arith::ConstantIntOp>(loc, iv.getType(), factor);
      // FIXME: Need to check `threads-per-warp` instead of hard-coded one.
      Value warpSize = builder.create<arith::ConstantIntOp>(loc, iv.getType(),
                                                            /*WARPSIZE*/ 32);

      // After enabling super-blocking, more blocks are launched per loop
      // iteration.
      auto *loopBody = forOp.getBody();
      OpBuilder b(loopBody, loopBody->begin());

      // Adjust loop step.
      forOp.setStep(factorValue);

      // Recalculate the linear program id from the IV and the warpId.
      // + warpId = gpu.thread_id x / 32;
      // + id = iv + (warpId % factor);
      Value tid = b.create<ascend_dpx::ThreadIdXOp>(loc, iv.getType());
      Value warpId = b.create<arith::DivUIOp>(loc, tid, warpSize);
      linearProgramId = b.create<arith::AddIOp>(
          loc, iv, b.create<arith::RemUIOp>(loc, warpId, factorValue));

      // Check the loop upper bound as the id may be out of that range.
      Value cond =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                  linearProgramId, forOp.getUpperBound());
      auto ifOp = b.create<scf::IfOp>(loc, cond);
      // Transfer the loop body.
      auto *thenBlock = ifOp.thenBlock();
      thenBlock->getOperations().splice(
          thenBlock->begin(), loopBody->getOperations(),
          std::next(Block::iterator(ifOp)), std::prev(loopBody->end()));

      // Now, the linear program is safe to be used in that `thenBlock`.
      builder.setInsertionPointToStart(thenBlock);
    }

    // Each logical program id keeps the location of the `tt.get_program_id`
    // op it replaces, so that pid_x/pid_y/pid_z stay on their own source lines.
    auto axisLoc = [&](mlir::triton::ProgramIDDim axis) -> Location {
      for (auto pidOp : programIdOps)
        if (pidOp.getAxis() == axis)
          return pidOp.getLoc();
      return loc;
    };
    LogicalProgramIds logicalPids =
        buildLogicalProgramIds(builder, axisLoc(mlir::triton::ProgramIDDim::X),
                               axisLoc(mlir::triton::ProgramIDDim::Y),
                               axisLoc(mlir::triton::ProgramIDDim::Z),
                               linearProgramId, grid, gridRemainderHelper);

    auto replaceProgramId = [&logicalPids](mlir::triton::GetProgramIdOp op) {
      Value replacement = logicalPids.x;
      switch (op.getAxis()) {
      case mlir::triton::ProgramIDDim::X:
        replacement = logicalPids.x;
        break;
      case mlir::triton::ProgramIDDim::Y:
        replacement = logicalPids.y;
        break;
      case mlir::triton::ProgramIDDim::Z:
        replacement = logicalPids.z;
        break;
      }
      op.replaceAllUsesWith(replacement);
      op.erase();
    };
    for (auto op : programIdOps)
      replaceProgramId(op);

    // Collect all `tt.return`s within that loop.
    SmallVector<mlir::triton::ReturnOp> retOps;
    forOp.walk([&](Operation *op) {
      if (auto retOp = dyn_cast<mlir::triton::ReturnOp>(op))
        retOps.push_back(retOp);
    });
    // Erase all 'tt.return's and replace them with `scf.yield` if the
    // function body has multiple blocks.
    for (auto retOp : retOps) {
      if (!originalFuncHasOneBlock) {
        OpBuilder b(retOp);
        b.create<scf::YieldOp>(retOp.getLoc(), retOp.getOperands());
      }
      retOp.erase();
    }
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createSIMTAutoBlockifyPass(unsigned factor) {
  return createSIMTAutoBlockifyPass(factor, {});
}

std::unique_ptr<mlir::Pass>
createSIMTAutoBlockifyPass(unsigned factor, StringRef gridRemainderHelper) {
  return std::make_unique<SIMTAutoBlockifyPass>(factor, gridRemainderHelper);
}

} // namespace triton
} // namespace bishengir
