//===- RequestWarpLayout.cpp - Select a verified sampler layout ----------===//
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
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "bishengir/Dialect/Triton/Pipelines/Passes.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include <functional>

#define DEBUG_TYPE "request-warp-layout"

using namespace mlir;

namespace bishengir::regbase {
namespace {
using TritonFuncOp = mlir::triton::FuncOp;
constexpr StringLiteral guardedRemainderHelperName =
    "_bishengir_guarded_native_u32_remainder";

static bool hasSamplerInput(ModuleOp module, std::string &reason) {
  SmallVector<TritonFuncOp> functions;
  module.walk([&](TritonFuncOp function) { functions.push_back(function); });
  if (functions.size() != 1 || !functions.front().isPublic() ||
      !functions.front().getBody().hasOneBlock()) {
    reason = "expected one public sampler program";
    return false;
  }
  unsigned scans = 0;
  bool supportedScans = true;
  module.walk([&](mlir::triton::ScanOp scan) {
    auto type = dyn_cast<RankedTensorType>(scan.getOperand(0).getType());
    supportedScans &= scan->getNumOperands() == 1 &&
                      scan->getNumResults() == 1 && type &&
                      type.hasStaticShape() && type.getRank() == 1 &&
                      type.getElementType().isF32() && scan.getAxis() == 0 &&
                      !scan.getReverse();
    ++scans;
  });
  if (scans != 2 || !supportedScans) {
    reason = "expected two rank-one forward floating sampler scans";
    return false;
  }
  SmallVector<mlir::triton::StoreOp> stores;
  module.walk([&](mlir::triton::StoreOp store) { stores.push_back(store); });
  if (stores.size() != 1 || stores.front().getMask() ||
      isa<RankedTensorType>(stores.front().getValue().getType()) ||
      stores.front()->getBlock() != &functions.front().getBody().front() ||
      !isa_and_nonnull<mlir::triton::ReturnOp>(stores.front()->getNextNode())) {
    reason = "expected one unconditional final scalar sampler store";
    return false;
  }
  return true;
}

static void clearSamplerProvenance(ModuleOp module) {
  module.walk([](Operation *op) {
    op->removeAttr(bishengir::sampler::kFineSelection);
    op->removeAttr(bishengir::sampler::kCoarseSelection);
  });
}

// Recreate the two-warp sum in a single warp: accumulate the original
// per-thread pairs, fold each 32-lane subtotal, then add the two subtotals.
static Value pairFold(mlir::triton::ReduceOp old) {
  OpBuilder b(old);
  Location loc = old.getLoc();
  auto ty = cast<RankedTensorType>(old.getOperand(0).getType());
  int64_t n = ty.getNumElements();
  auto tensor = [&](ArrayRef<int64_t> shape, Type element) {
    return RankedTensorType::get(shape, element);
  };
  Value packed = b.create<mlir::triton::ReshapeOp>(
      loc, tensor({n / 128, 2, 32, 2}, b.getF32Type()), old.getOperand(0));
  packed = b.create<mlir::triton::TransOp>(loc, packed,
                                           ArrayRef<int32_t>{0, 3, 1, 2});
  packed = b.create<mlir::triton::ReshapeOp>(
      loc, tensor({n / 64, 2, 32}, b.getF32Type()), packed);
  auto fold = b.create<mlir::triton::ReduceOp>(loc, ValueRange{packed}, 0);
  {
    OpBuilder::InsertionGuard guard(b);
    auto *body = new Block;
    fold.getCombineOp().push_back(body);
    body->addArguments({b.getF32Type(), b.getF32Type()}, {loc, loc});
    b.setInsertionPointToStart(body);
    Value sum = b.create<arith::AddFOp>(loc, body->getArgument(0),
                                        body->getArgument(1));
    b.create<mlir::triton::ReduceReturnOp>(loc, ValueRange{sum});
  }
  Value partial = fold->getResult(0);
  auto lanesTy = tensor({2, 32}, b.getI32Type());
  for (int distance : {16, 8, 4, 2, 1}) {
    auto laneTy = tensor({32}, b.getI32Type());
    Value lane = b.create<mlir::triton::MakeRangeOp>(loc, laneTy, 0, 32);
    Value shift = b.create<arith::ConstantOp>(
        loc, laneTy, DenseIntElementsAttr::get(laneTy, distance));
    Value offsetsValue = b.create<arith::XOrIOp>(loc, lane, shift);
    offsetsValue = b.create<mlir::triton::ExpandDimsOp>(loc, offsetsValue, 0);
    offsetsValue =
        b.create<mlir::triton::BroadcastOp>(loc, lanesTy, offsetsValue);
    Value peer =
        b.create<mlir::triton::GatherOp>(loc, partial, offsetsValue, 1);
    partial = b.create<arith::AddFOp>(loc, partial, peer);
  }
  auto zeroTy = tensor({2, 1}, b.getI32Type());
  Value zero = b.create<arith::ConstantOp>(
      loc, zeroTy, DenseIntElementsAttr::get(zeroTy, 0));
  Value totals = b.create<mlir::triton::GatherOp>(loc, partial, zero, 1);
  totals = b.create<mlir::triton::ReshapeOp>(loc, tensor({2}, b.getF32Type()),
                                             totals);
  totals = b.create<mlir::triton::ExpandDimsOp>(loc, totals, 0);
  auto split = b.create<mlir::triton::SplitOp>(loc, totals);
  // Match frontend scalar split: tensor<1x2> -> two tensor<1> values.
  Value a = b.create<mlir::triton::UnsplatOp>(loc, split.getResult(0));
  Value c = b.create<mlir::triton::UnsplatOp>(loc, split.getResult(1));
  return b.create<arith::AddFOp>(loc, a, c);
}

static bool supportedModule(ModuleOp module, std::string &reason) {
  unsigned funcs = 0;
  unsigned floatingSums = 0, floatingScans = 0;
  bool valid = true;
  auto reject = [&](StringRef why) {
    if (valid)
      reason = why.str();
    valid = false;
  };
  std::function<bool(Attribute)> hasPhysicalContract = [&](Attribute attr) {
    if (auto dict = dyn_cast<DictionaryAttr>(attr)) {
      for (NamedAttribute item : dict) {
        StringRef key = item.getName().strref();
        if (key.contains("warp") || key.contains("thread") ||
            key.contains("layout") || key.contains("shared") ||
            key.contains("barrier") || key.contains("launch") ||
            hasPhysicalContract(item.getValue()))
          return true;
      }
    } else if (auto array = dyn_cast<ArrayAttr>(attr)) {
      for (Attribute item : array)
        if (hasPhysicalContract(item))
          return true;
    }
    return false;
  };
  module.walk([&](Operation *op) {
    if (hasPhysicalContract(op->getAttrDictionary()))
      reject("explicit physical layout contract");
    StringRef name = op->getName().getStringRef();
    if (auto func = dyn_cast<TritonFuncOp>(op)) {
      ++funcs;
      if (!func.isPublic() || !func.getBody().hasOneBlock()) {
        reject("function boundary");
        return;
      }
      for (auto arg : func.getArguments())
        if (isa<mlir::triton::PointerType>(arg.getType())) {
          auto align = func.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(),
                                                          "tt.divisibility");
          if (!align || align.getInt() < 16)
            reject("unproven paired-load layout");
        }
    }
    if (isa<ModuleOp, TritonFuncOp>(op))
      return;
    for (Type type : op->getResultTypes())
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        if (tensor.getEncoding() || !tensor.hasStaticShape() ||
            tensor.getRank() != 1 ||
            !llvm::is_contained(
                ArrayRef<int64_t>{1, 2, 4, 8, 16, 32, 128, 256, 512},
                tensor.getNumElements()))
          reject("unproven tensor layout");
    if (auto add = dyn_cast<arith::AddFOp>(op))
      if (add.getFastmath() != arith::FastMathFlags::none)
        reject("floating math contract");
    if (name.starts_with("arith."))
      return;
    if (!llvm::is_contained(
            ArrayRef<StringRef>{"tt.get_program_id", "tt.addptr", "tt.load",
                                "tt.store", "tt.splat", "tt.bitcast",
                                "tt.make_range", "tt.reduce",
                                "tt.reduce.return", "tt.scan", "tt.scan.return",
                                "tt.return", "scf.if", "scf.yield"},
            name))
      reject("unsupported operation, synchronization or program state");
    if (auto load = dyn_cast<mlir::triton::LoadOp>(op))
      if (load.getIsVolatile())
        reject("volatile global state");
    if (auto scan = dyn_cast<mlir::triton::ScanOp>(op)) {
      if (scan.getAxis() != 0 || scan.getReverse())
        reject("scan direction or axis");
      auto &body = scan.getCombineOp().front();
      if (body.getOperations().size() != 2 ||
          !isa<arith::AddFOp, arith::AddIOp>(body.front()))
        reject("unsupported scan combiner");
      if (auto type = dyn_cast<RankedTensorType>(scan.getOperand(0).getType()))
        if (type.hasStaticShape() && type.getElementType().isF32() &&
            type.getNumElements() >= 128)
          ++floatingScans;
    }
    if (isa<mlir::triton::ReduceOp, mlir::triton::ScanOp>(op)) {
      auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!input || (isa<FloatType>(input.getElementType()) &&
                     !input.getElementType().isF32()))
        reject("unsupported floating element type");
      Block &body = op->getRegion(0).front();
      if (body.getOperations().size() != 2 || body.getNumArguments() != 2 ||
          body.front().getNumOperands() != 2 ||
          body.front().getNumResults() != 1 ||
          body.front().getOperand(0) != body.getArgument(0) ||
          body.front().getOperand(1) != body.getArgument(1) ||
          body.back().getNumOperands() != 1 ||
          body.back().getOperand(0) != body.front().getResult(0))
        reject("noncanonical collective operand order");
      if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
        reject("tuple collective");
        return;
      }
      if (auto reduce = dyn_cast<mlir::triton::ReduceOp>(op)) {
        if (reduce.getAxis() != 0)
          reject("collective axis");
        Operation *combiner = reduce.getSingleCombiner();
        if (!combiner ||
            !isa<arith::AddFOp, arith::AddIOp, arith::MaxSIOp>(combiner))
          reject("unsupported reduction tree");
        if (isa_and_nonnull<arith::AddFOp>(combiner) && input &&
            input.getElementType().isF32())
          ++floatingSums;
      }
    }
  });
  auto pointerRoot = [&](Value pointer) -> Value {
    while (auto *def = pointer.getDefiningOp()) {
      if (isa<mlir::triton::AddPtrOp, mlir::triton::SplatOp>(def))
        pointer = def->getOperand(0);
      else
        return Value();
    }
    return isa<BlockArgument>(pointer) ? pointer : Value();
  };
  module.walk([&](mlir::triton::LoadOp op) {
    Value root = pointerRoot(op.getPtr());
    if (!root)
      reject("unproven load pointer provenance");
  });
  SmallVector<mlir::triton::StoreOp> writes;
  module.walk([&](mlir::triton::StoreOp op) {
    Value root = pointerRoot(op.getPtr());
    if (!root || isa<RankedTensorType>(op.getValue().getType()))
      reject("unproven scalar output ownership");
    writes.push_back(op);
  });
  if (funcs != 1)
    reject("multiple kernels or callees");
  if (!floatingSums || !floatingScans)
    reject("missing supported floating sampler collectives");
  if (writes.size() != 1) {
    reject("expected one final scalar sampler store");
  } else {
    auto store = writes.front();
    if (store.getMask())
      reject("sampler output store must be unconditional");
    auto func = store->getParentOfType<TritonFuncOp>();
    if (!func || store->getBlock() != &func.getBody().front() ||
        !isa_and_nonnull<mlir::triton::ReturnOp>(store->getNextNode()))
      reject("sampler store must immediately precede the program return");

    // Positive eligibility comes from the supported fine and coarse selection
    // rewrites, and both selections must contribute to the final output. A
    // module merely containing unrelated collectives or marked dead branches
    // is not a supported sampler.
    llvm::DenseSet<Value> visited;
    SmallVector<Value> pending{store.getValue()};
    bool fine = false, coarse = false;
    while (!pending.empty()) {
      Value value = pending.pop_back_val();
      Operation *op = value.getDefiningOp();
      if (!op || !visited.insert(value).second)
        continue;
      if (auto branch = dyn_cast<scf::IfOp>(op)) {
        fine |= branch->hasAttr(bishengir::sampler::kFineSelection);
        coarse |= branch->hasAttr(bishengir::sampler::kCoarseSelection);
        unsigned resultIndex = cast<OpResult>(value).getResultNumber();
        for (Region &region : branch->getRegions())
          for (Block &block : region)
            pending.push_back(block.getTerminator()->getOperand(resultIndex));
      }
      llvm::append_range(pending, op->getOperands());
    }
    if (!fine || !coarse)
      reject("missing dependent supported fine and coarse sampler selections");
  }
  // Source tt.get_program_id instances are unordered SPMD programs, already
  // permitted to execute concurrently. This is a scheduling refinement for
  // race-free source launches, not parallelization of an ordered source loop.
  // The whitelist excludes atomics, synchronization, calls and other effects;
  // all reads precede the single unconditional final store in each program.
  // Retiling therefore preserves each program's read-before-write order. This
  // does NOT infer no-alias from distinct arguments, nor injectivity from a
  // scalar/indirect store: conflicting unordered accesses must already obey
  // the source memory model, irrespective of the chosen physical schedule.
  return valid;
}

struct RequestWarpLayoutPass final
    : public PassWrapper<RequestWarpLayoutPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RequestWarpLayoutPass)
  BiShengIRCompileMainConfig config;
  RequestWarpLayoutPass(const BiShengIRCompileMainConfig &c) : config(c) {}
  RequestWarpLayoutPass(const RequestWarpLayoutPass &p)
      : PassWrapper(p), config(p.config) {}
  StringRef getArgument() const final { return "request-warp-layout"; }
  void getDependentDialects(DialectRegistry &registry) const final {
    bishengir::triton::LowerTritonPipelineOptions options;
    setupLowerTritonPipelineOptions(options, config);
    OpPassManager pipeline(ModuleOp::getOperationName(),
                           OpPassManager::Nesting::Implicit);
    pipeline.addPass(bishengir::triton::createOptimizeLoadsPass(true));
    pipeline.addPass(sampler::createSparseTokenPass());
    pipeline.addPass(sampler::createDeferredCoarseCrossingPass());
    buildRequestLayoutInputPipeline(pipeline, config);
    bishengir::triton::buildLowerTritonPipeline(pipeline, options);
    pipeline.getDependentDialects(registry);
  }

  bool
  verifyLayouts(ModuleOp source,
                const bishengir::triton::LowerTritonPipelineOptions &options,
                std::string &reason, StringRef gridRemainderHelper = {}) {
    bool nativeOnly = !gridRemainderHelper.empty();
    PassManager trial(source.getContext(), ModuleOp::getOperationName(),
                      OpPassManager::Nesting::Implicit);
    bishengir::triton::buildTritonLayoutPipeline(trial, options,
                                                 gridRemainderHelper);
    unsigned expectedCollectives = 0;
    source.walk([&](Operation *op) {
      if (!isa<mlir::triton::ScanOp, mlir::triton::ReduceOp>(op))
        return;
      if (op->getNumOperands() == 1)
        if (auto type = dyn_cast<RankedTensorType>(op->getOperand(0).getType()))
          if (type.getElementType().isF32() &&
              (!nativeOnly || type.getRank() == 1))
            ++expectedCollectives;
    });
    OwningOpRef<ModuleOp> clone(cast<ModuleOp>(source->clone()));
    // A separate pass manager permits a detached trial. Dynamic runPipeline
    // requires a descendant of the current operation and would temporarily
    // expose the clone (and its symbols) inside the source module.
    ScopedDiagnosticHandler diagnostics(source.getContext(),
                                        [](Diagnostic &) { return success(); });
    bool valid = succeeded(trial.run(*clone));
    // The explicit FP32 tree assumes ordinary collective lowering. A tuned
    // multidimensional reduction can accumulate its partial sums differently.
    if (valid && mlir::triton::util::getPassColumnDigit(*clone, "reduce-op")) {
      reason = "custom reduction tuning";
      return false;
    }
    unsigned collectives = 0;
    clone->walk([&](Operation *op) {
      if (!isa<mlir::triton::ScanOp, mlir::triton::ReduceOp>(op))
        return;
      if (op->getNumOperands() != 1) {
        valid = false;
        return;
      }
      auto type = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!type || !type.getElementType().isF32())
        return;
      // Explicit large pair-fold reductions have a separate emitted-tree
      // proof. Native short reductions still need both layout checks: at most
      // 32 lanes and one element per thread use the same single-warp tree;
      // unused extra warps add no operands.
      if (nativeOnly && type.getRank() != 1)
        return;
      ++collectives;
      auto encoding = dyn_cast_or_null<mlir::triton::gpu::BlockedEncodingAttr>(
          type.getEncoding());
      unsigned requiredSPT = type.getNumElements() >= 128 ? 2 : 1;
      if (!encoding || type.getRank() != 1 ||
          encoding.getSizePerThread()[0] != requiredSPT ||
          encoding.getThreadsPerWarp()[0] != 32 ||
          encoding.getWarpsPerCTA()[0] != unsigned(options.numWarps))
        valid = false;
    });
    if (!valid || collectives != expectedCollectives) {
      reason = "unproven original or candidate collective layout";
      return false;
    }
    return true;
  }

  void installGuardedRemainderHelper(ModuleOp module) {
    OpBuilder b(module.getContext());
    Location loc = module.getLoc();
    b.setInsertionPointToStart(module.getBody());
    auto type = LLVM::LLVMFunctionType::get(b.getI32Type(),
                                            {b.getI32Type(), b.getI32Type()});
    auto function = b.create<LLVM::LLVMFuncOp>(loc, guardedRemainderHelperName,
                                               type, LLVM::Linkage::Internal);
    function->setAttr("passthrough",
                      b.getArrayAttr({b.getStringAttr("noinline")}));
    function->setAttr(
        mlir::hivm_regbaseintrins::kDavinciCallingConvAttrName,
        mlir::hivm_regbaseintrins::SIMT_CallableAttr::get(b.getContext()));
    Block *entry = function.addEntryBlock(b);
    b.setInsertionPointToStart(entry);
    Value remainder = b.create<LLVM::URemOp>(loc, entry->getArgument(0),
                                             entry->getArgument(1));
    remainder.getDefiningOp()->setAttr("bishengir.guarded_native_urem",
                                       b.getUnitAttr());
    b.create<LLVM::ReturnOp>(loc, ValueRange{remainder});
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    bishengir::triton::LowerTritonPipelineOptions options;
    setupLowerTritonPipelineOptions(options, config);
    std::string reason;
    bool accept = true;
    if (SymbolTable::lookupSymbolIn(module, guardedRemainderHelperName)) {
      accept = false;
      reason = "guarded remainder helper symbol collision";
    }
    if (accept)
      accept = hasSamplerInput(module, reason);
    if (accept) {
      OwningOpRef<ModuleOp> candidate(cast<ModuleOp>(module->clone()));
      // Provenance is supplied only by successful rewrites in this trial,
      // never by a pre-existing attribute on the source program.
      clearSamplerProvenance(*candidate);
      PassManager prepare(module.getContext(), ModuleOp::getOperationName(),
                          OpPassManager::Nesting::Implicit);
      prepare.addPass(bishengir::triton::createOptimizeLoadsPass(true));
      prepare.addPass(sampler::createSparseTokenPass());
      prepare.addPass(sampler::createDeferredCoarseCrossingPass());
      buildRequestLayoutInputPipeline(prepare, config);
      {
        ScopedDiagnosticHandler diagnostics(
            module.getContext(), [](Diagnostic &) { return success(); });
        accept = succeeded(prepare.run(*candidate));
      }
      if (!accept)
        reason = "sampler preparation failed";
      if (accept)
        accept = supportedModule(*candidate, reason);
      if (accept)
        accept = verifyLayouts(*candidate, options, reason);
      SmallVector<mlir::triton::ReduceOp> sums;
      if (accept)
        candidate->walk([&](mlir::triton::ReduceOp op) {
          if (isa_and_nonnull<arith::AddFOp>(op.getSingleCombiner()) &&
              cast<RankedTensorType>(op.getOperand(0).getType())
                      .getNumElements() >= 128)
            sums.push_back(op);
        });
      for (auto sum : sums) {
        Value replacement = pairFold(sum);
        sum->getResult(0).replaceAllUsesWith(replacement);
        sum.erase();
      }
      bishengir::triton::LowerTritonPipelineOptions candidateOptions;
      setupLowerTritonPipelineOptions(candidateOptions, config);
      candidateOptions.numWarps = 1;
      candidateOptions.superBlockFactor = 16;
      candidateOptions.tritonMetadataOutput = "";
      if (accept) {
        clearSamplerProvenance(*candidate);
        installGuardedRemainderHelper(*candidate);
        accept = verifyLayouts(*candidate, candidateOptions, reason,
                               guardedRemainderHelperName);
      }
      if (accept) {
        PassManager trial(module.getContext(), ModuleOp::getOperationName(),
                          OpPassManager::Nesting::Implicit);
        bishengir::triton::buildLowerTritonPipeline(trial, candidateOptions,
                                                    guardedRemainderHelperName);
        ScopedDiagnosticHandler diagnostics(
            module.getContext(), [](Diagnostic &) { return success(); });
        accept =
            succeeded(trial.run(*candidate)) && succeeded(verify(*candidate));
        if (!accept)
          reason = "candidate lowering or verification failed";
      }
      if (accept) {
        // Commit the already verified lowering and its helper together. No
        // fallible candidate work remains after replacing the original body.
        module->setAttrs((*candidate)->getAttrs());
        module.getBodyRegion().takeBody(candidate->getBodyRegion());
        LLVM_DEBUG(llvm::dbgs() << "Selected one warp per request\n");
        if (!options.tritonMetadataOutput.empty()) {
          OpPassManager metadata(ModuleOp::getOperationName());
          metadata.addPass(bishengir::triton::createGetTritonMetadataPass(
              {options.tritonMetadataOutput}));
          if (failed(runPipeline(metadata, module)))
            signalPassFailure();
        }
        return;
      }
    }
    LLVM_DEBUG(llvm::dbgs()
               << "Keeping original request layout: " << reason << "\n");
    OpPassManager nested(ModuleOp::getOperationName(),
                         OpPassManager::Nesting::Implicit);
    buildRequestLayoutInputPipeline(nested, config);
    bishengir::triton::buildLowerTritonPipeline(nested, options);
    if (failed(runPipeline(nested, getOperation())))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass>
createRequestWarpLayoutPass(const BiShengIRCompileMainConfig &config) {
  return std::make_unique<RequestWarpLayoutPass>(config);
}
} // namespace bishengir::regbase
