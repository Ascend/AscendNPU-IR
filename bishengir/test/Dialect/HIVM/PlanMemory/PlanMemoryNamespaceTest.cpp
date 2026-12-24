//===- PlanMemoryNamespaceTest.cpp - subset planning entry tests ----------===//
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
// Contract tests for `hivm::PlanNamespaceOfLocalBuffer`, the member-subset
// entry of the local memory planner. The entry plans the addresses of a chosen
// subset of a function's local allocations and reports their byte offsets and
// the total footprint, so the caller can place a buffer region without planning
// the whole function.
//
// The tests call the entry directly to check subset isolation, hardware-aligned
// byte offsets, offset reuse when lifetimes allow it, and silent rejection of
// inputs the planner cannot handle.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/PlanMemory.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "gtest/gtest.h"

#include <memory>
#include <optional>
#include <string>

using namespace mlir;

namespace {

constexpr uint64_t kUBAlignmentBytes = 32;
constexpr uint64_t kMemberBytes = 4096;
constexpr uint64_t kMemberBits = kMemberBytes * 8;
constexpr uint64_t kBudgetBits = 128 * 1024 * 8;

/// The device spec entries `MemPlan::InitMemSpecsFromModule` reads. A module
/// that carries all of them is plannable.
constexpr StringLiteral kFullSpec =
    R"(#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, )"
    R"(#dlti.dl_entry<"L1_SIZE", 4194304 : i32>, )"
    R"(#dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, )"
    R"(#dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, )"
    R"(#dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, )"
    R"(#dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>)";

/// Only the buffer sizes, the shape a hand-written module tends to have. The
/// planner reads the three align entries unconditionally, so this spec must be
/// refused rather than crash.
constexpr StringLiteral kSizesOnlySpec =
    R"(#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, )"
    R"(#dlti.dl_entry<"L1_SIZE", 4194304 : i32>, )"
    R"(#dlti.dl_entry<"L0C_SIZE", 2097152 : i32>)";

/// Owns the context the tests parse into, with the dialects the modules below
/// spell out.
class PlanMemoryNamespaceTest : public ::testing::Test {
protected:
  void SetUp() override {
    registry
        .insert<hivm::HIVMDialect, hacc::HACCDialect, DLTIDialect,
                annotation::AnnotationDialect, func::FuncDialect,
                memref::MemRefDialect, arith::ArithDialect, scf::SCFDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
    // Count what the code under test reports. The entry is required to fail
    // silently, and a counter is the only way to assert that without relying on
    // the absence of a printed line.
    diagnosticHandler = std::make_unique<ScopedDiagnosticHandler>(
        &context, [this](Diagnostic &) { ++reportedDiagnostics; });
  }

  /// Diagnostics reported since the test fixture was set up.
  unsigned reportedDiagnostics{0};

  /// Wrap `body` in a module, optionally carrying a target system spec and
  /// extra module attributes such as `hacc.target`.
  OwningOpRef<ModuleOp> parse(StringRef body, StringRef spec = kFullSpec,
                              StringRef extraAttrs = StringRef()) {
    std::string attrs;
    if (!spec.empty()) {
      attrs += "dlti.target_system_spec = "
               "#dlti.target_system_spec<\"NPU\" : #hacc.target_device_spec<";
      attrs += spec.str();
      attrs += ">>";
    }
    if (!extraAttrs.empty()) {
      if (!attrs.empty())
        attrs += ", ";
      attrs += extraAttrs.str();
    }
    std::string source = "module";
    if (!attrs.empty())
      source += " attributes {" + attrs + "}";
    source += " {\n";
    source += body.str();
    source += "\n}\n";
    return parseSourceString<ModuleOp>(source, &context);
  }

private:
  DialectRegistry registry;
  MLIRContext context;
  std::unique_ptr<ScopedDiagnosticHandler> diagnosticHandler;
};

/// The single `func.func` of a module the tests below parse.
func::FuncOp getSingleFunction(ModuleOp module) {
  auto funcs = module.getOps<func::FuncOp>();
  return funcs.empty() ? func::FuncOp() : *funcs.begin();
}

/// The allocations of `func`, in program order.
SmallVector<Value> getAllocations(func::FuncOp func) {
  SmallVector<Value> allocations;
  func.walk(
      [&](memref::AllocOp alloc) { allocations.push_back(alloc.getResult()); });
  return allocations;
}

/// Two 4 KiB buffers whose lifetimes are disjoint: the second allocation is
/// created after the first buffer is last read.
constexpr StringLiteral kDisjointLifetimes = R"mlir(
  func.func @disjoint(%x: memref<1024xf32, #hivm.address_space<gm>>,
                      %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    %b = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%b : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%b : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// Two 4 KiB buffers that are live at the same time: both are written before
/// either is read.
constexpr StringLiteral kOverlappingLifetimes = R"mlir(
  func.func @overlap(%x: memref<1024xf32, #hivm.address_space<gm>>,
                     %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    %b = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%b : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%b : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// Three 4 KiB buffers, all live at the same time.
constexpr StringLiteral kThreeOverlapping = R"mlir(
  func.func @three(%x: memref<1024xf32, #hivm.address_space<gm>>,
                   %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    %b = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    %c = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%b : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%c : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%b : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%c : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// A single 4 KiB buffer: the smallest subset a region can have.
constexpr StringLiteral kSingleMember = R"mlir(
  func.func @single(%x: memref<1024xf32, #hivm.address_space<gm>>,
                    %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// The same buffer with a multi-buffer mark: one member would own two slots.
constexpr StringLiteral kMultiBufferMember = R"mlir(
  func.func @multi(%x: memref<1024xf32, #hivm.address_space<gm>>,
                   %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// A regbase SIMT function: its UB is sized from the pass's SIMT configuration.
constexpr StringLiteral kSimtFunction = R"mlir(
  func.func @simt(%x: memref<1024xf32, #hivm.address_space<gm>>,
                  %y: memref<1024xf32, #hivm.address_space<gm>>) attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// A UB allocation whose extent is only known at run time.
constexpr StringLiteral kDynamicShape = R"mlir(
  func.func @dynamic(%x: memref<1024xf32, #hivm.address_space<gm>>,
                     %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %n = arith.constant 1024 : index
    %a = memref.alloc(%n) : memref<?xf32, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %v = memref.load %a[%c0] : memref<?xf32, #hivm.address_space<ub>>
    memref.store %v, %a[%c0] : memref<?xf32, #hivm.address_space<ub>>
    return
  }
)mlir";

/// A UB allocation together with a view of it through an op the analysis does
/// not recognise. The allocation keeps the function plannable in principle, so
/// only the unrecognised op can make the traversal give up.
constexpr StringLiteral kUnknownOpOnUB = R"mlir(
  func.func @unknown(%x: memref<1024xf32, #hivm.address_space<gm>>,
                     %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    %c0_i64 = arith.constant 0 : i64
    %view = hivm.hir.pointer_cast(%c0_i64) [] : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    hivm.hir.store ins(%view : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// A preload mark whose allocation is not inside a loop-like operation: the
/// analysis has nowhere to attach the preload buffer and gives up.
constexpr StringLiteral kPreloadOutsideLoop = R"mlir(
  func.func @preload(%x: memref<1024xf32, #hivm.address_space<gm>>,
                     %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
    annotation.mark %a {hivm.preload_local_buffer} : memref<1024xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%x : memref<1024xf32, #hivm.address_space<gm>>)
                  outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                   outs(%y : memref<1024xf32, #hivm.address_space<gm>>)
    return
  }
)mlir";

/// One buffer allocated in L1 instead of UB.
constexpr StringLiteral kL1Buffer = R"mlir(
  func.func @l1(%x: memref<1024xf32, #hivm.address_space<gm>>,
                %y: memref<1024xf32, #hivm.address_space<gm>>) {
    %a = memref.alloc() : memref<1024xf32, #hivm.address_space<cbuf>>
    return
  }
)mlir";

/// Use the same local analysis settings as the region planner.
hivm::MemLivenessAnalysis localAnalysis(func::FuncOp func) {
  return hivm::MemLivenessAnalysis(func, hivm::MemPlanMode::LOCAL_MEM_PLAN,
                                   /*disableTightlyCoupledBufferReuse=*/false,
                                   hivm::PlanMemoryUBCopyBankMode::OFF);
}

/// Plan one subset of a fresh function.
std::optional<hivm::NamespacePlanResult> planSubset(func::FuncOp func,
                                                    hivm::AddressSpace space,
                                                    ArrayRef<Value> members,
                                                    uint64_t budgetBits) {
  auto liveness = localAnalysis(func);
  liveness.build();
  return hivm::PlanNamespaceOfLocalBuffer(liveness, space, members, budgetBits);
}

TEST_F(PlanMemoryNamespaceTest, ReusesLivenessAfterBudgetRejection) {
  auto module = parse(kThreeOverlapping);
  ASSERT_NE(module.get(), nullptr);
  auto func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  auto allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 3u);
  auto liveness = localAnalysis(func);
  liveness.build();
  ArrayRef<Value> members(allocations);
  EXPECT_FALSE(hivm::PlanNamespaceOfLocalBuffer(
      liveness, hivm::AddressSpace::UB, members.take_front(2), kMemberBits));
  auto result = hivm::PlanNamespaceOfLocalBuffer(
      liveness, hivm::AddressSpace::UB, members.drop_front(), 2 * kMemberBits);
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->offsetsBytes.contains(allocations[0]));
  EXPECT_TRUE(result->offsetsBytes.contains(allocations[1]));
  EXPECT_TRUE(result->offsetsBytes.contains(allocations[2]));
  EXPECT_EQ(result->footprintBits, 2 * kMemberBits);
}

/// Only the members the caller names are planned; the rest of the function's
/// allocations keep their own plan.
TEST_F(PlanMemoryNamespaceTest, PlansOnlyTheRequestedMembers) {
  OwningOpRef<ModuleOp> module = parse(kThreeOverlapping);
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 3u);

  SmallVector<Value> members = {allocations[0], allocations[1]};
  std::optional<hivm::NamespacePlanResult> result =
      planSubset(func, hivm::AddressSpace::UB, members, kBudgetBits);
  ASSERT_TRUE(result.has_value());

  EXPECT_EQ(result->offsetsBytes.size(), 2u);
  EXPECT_TRUE(result->offsetsBytes.contains(allocations[0]));
  EXPECT_TRUE(result->offsetsBytes.contains(allocations[1]));
  EXPECT_FALSE(result->offsetsBytes.contains(allocations[2]));

  for (Value member : members) {
    uint64_t offset = result->offsetsBytes.at(member);
    EXPECT_EQ(offset % kUBAlignmentBytes, 0u)
        << "offset is not hardware aligned";
    EXPECT_LT(offset, kBudgetBits / 8) << "offset is outside the budget";
  }
  EXPECT_LE(result->footprintBits, kBudgetBits);
}

/// Two members written by the DMA pipe keep their own offsets even when their
/// lifetimes are disjoint: the ring is single buffered per pipe, so sharing an
/// offset would make the next load wait for the previous member's reader. The
/// subset plan builds the DMA classification for exactly this decision.
TEST_F(PlanMemoryNamespaceTest, KeepsDisjointDmaMembersApart) {
  OwningOpRef<ModuleOp> module = parse(kDisjointLifetimes);
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 2u);

  std::optional<hivm::NamespacePlanResult> result =
      planSubset(func, hivm::AddressSpace::UB, allocations, kBudgetBits);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->offsetsBytes.size(), 2u);

  EXPECT_EQ(result->offsetsBytes.at(allocations[0]), 0u);
  EXPECT_EQ(result->offsetsBytes.at(allocations[1]), kMemberBytes);
  EXPECT_EQ(result->footprintBits, 2 * kMemberBits);
}

/// Two simultaneously live 4 KiB members fit within the same 8 KiB slice
/// budget at distinct hardware-aligned byte offsets.
TEST_F(PlanMemoryNamespaceTest, PacksOverlappingLifetimesWithinSliceBudget) {
  OwningOpRef<ModuleOp> module = parse(kOverlappingLifetimes);
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 2u);

  std::optional<hivm::NamespacePlanResult> result =
      planSubset(func, hivm::AddressSpace::UB, allocations, 2 * kMemberBits);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->offsetsBytes.size(), 2u);

  EXPECT_EQ(result->offsetsBytes.at(allocations[0]), 0u);
  EXPECT_EQ(result->offsetsBytes.at(allocations[1]), kMemberBytes);
  EXPECT_EQ(result->footprintBits, 2 * kMemberBits);
}

/// Both scalar buffers are live before either is stored, so each needs its
/// own hardware-aligned slot even though its payload is only four bytes.
TEST_F(PlanMemoryNamespaceTest, IncludesHardwareAlignmentPadding) {
  OwningOpRef<ModuleOp> module = parse(R"mlir(
    func.func @padding(%x: memref<1xf32, #hivm.address_space<gm>>,
                       %y: memref<1xf32, #hivm.address_space<gm>>) {
      %a = memref.alloc() : memref<1xf32, #hivm.address_space<ub>>
      %b = memref.alloc() : memref<1xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%x : memref<1xf32, #hivm.address_space<gm>>)
                    outs(%a : memref<1xf32, #hivm.address_space<ub>>)
      hivm.hir.load ins(%x : memref<1xf32, #hivm.address_space<gm>>)
                    outs(%b : memref<1xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<1xf32, #hivm.address_space<ub>>)
                     outs(%y : memref<1xf32, #hivm.address_space<gm>>)
      hivm.hir.store ins(%b : memref<1xf32, #hivm.address_space<ub>>)
                     outs(%y : memref<1xf32, #hivm.address_space<gm>>)
      return
    }
  )mlir");
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 2u);

  auto result =
      planSubset(func, hivm::AddressSpace::UB, allocations, kBudgetBits);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->offsetsBytes.size(), 2u);
  EXPECT_EQ(result->offsetsBytes.at(allocations[0]), 0u);
  EXPECT_EQ(result->offsetsBytes.at(allocations[1]), kUBAlignmentBytes);
  EXPECT_EQ(result->footprintBits, 2 * kUBAlignmentBytes * 8);
}

/// A layout that does not fit the caller's budget is refused, so the caller can
/// fall back instead of writing offsets it cannot honour.
TEST_F(PlanMemoryNamespaceTest, RejectsFootprintOverBudget) {
  OwningOpRef<ModuleOp> module = parse(kOverlappingLifetimes);
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 2u);

  // The budget holds only one of the two live members.
  std::optional<hivm::NamespacePlanResult> result =
      planSubset(func, hivm::AddressSpace::UB, allocations, kMemberBits);
  EXPECT_FALSE(result.has_value());
}

/// A module without a target system spec, or with one that only carries the
/// buffer sizes, is refused instead of reading an absent align entry.
TEST_F(PlanMemoryNamespaceTest, RejectsIncompleteDeviceSpec) {

  OwningOpRef<ModuleOp> withoutSpec =
      parse(kDisjointLifetimes, /*spec=*/StringRef());
  ASSERT_NE(withoutSpec.get(), nullptr);
  func::FuncOp noSpecFunc = getSingleFunction(*withoutSpec);
  ASSERT_NE(noSpecFunc.getOperation(), nullptr);
  SmallVector<Value> noSpecAllocations = getAllocations(noSpecFunc);
  ASSERT_EQ(noSpecAllocations.size(), 2u);
  EXPECT_FALSE(planSubset(noSpecFunc, hivm::AddressSpace::UB, noSpecAllocations,
                          kBudgetBits)
                   .has_value());

  OwningOpRef<ModuleOp> sizesOnly = parse(kDisjointLifetimes, kSizesOnlySpec);
  ASSERT_NE(sizesOnly.get(), nullptr);
  func::FuncOp sizesOnlyFunc = getSingleFunction(*sizesOnly);
  ASSERT_NE(sizesOnlyFunc.getOperation(), nullptr);
  SmallVector<Value> sizesOnlyAllocations = getAllocations(sizesOnlyFunc);
  ASSERT_EQ(sizesOnlyAllocations.size(), 2u);
  EXPECT_FALSE(planSubset(sizesOnlyFunc, hivm::AddressSpace::UB,
                          sizesOnlyAllocations, kBudgetBits)
                   .has_value());
}

/// An empty member list has nothing to plan, and a member outside the requested
/// space is not a plannable allocation of it.
TEST_F(PlanMemoryNamespaceTest, RejectsEmptyMembersAndForeignSpace) {

  OwningOpRef<ModuleOp> module = parse(kOverlappingLifetimes);
  ASSERT_NE(module.get(), nullptr);
  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 2u);

  EXPECT_FALSE(
      planSubset(func, hivm::AddressSpace::UB, ArrayRef<Value>{}, kBudgetBits)
          .has_value());

  // UB buffers, L1 requested: the space filter must drop them all and the entry
  // must report the mismatch instead of planning a partial subset.
  EXPECT_FALSE(
      planSubset(func, hivm::AddressSpace::L1, allocations, kBudgetBits)
          .has_value());

  // An L1 buffer asked to plan as UB: the planner only plans UB allocations, so
  // the member cannot be served.
  OwningOpRef<ModuleOp> l1Module = parse(kL1Buffer);
  ASSERT_NE(l1Module.get(), nullptr);
  func::FuncOp l1Func = getSingleFunction(*l1Module);
  ASSERT_NE(l1Func.getOperation(), nullptr);
  SmallVector<Value> l1Allocations = getAllocations(l1Func);
  ASSERT_EQ(l1Allocations.size(), 1u);
  EXPECT_FALSE(
      planSubset(l1Func, hivm::AddressSpace::UB, l1Allocations, kBudgetBits)
          .has_value());
}

/// A region with one member still gets a layout: a single storage entry has
/// nothing to reuse with, so it must not be mistaken for a planning failure.
TEST_F(PlanMemoryNamespaceTest, PlansASingleMember) {
  OwningOpRef<ModuleOp> module = parse(kSingleMember);
  ASSERT_NE(module.get(), nullptr);
  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 1u);

  std::optional<hivm::NamespacePlanResult> result =
      planSubset(func, hivm::AddressSpace::UB, allocations, kBudgetBits);
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result->offsetsBytes.size(), 1u);
  EXPECT_EQ(result->offsetsBytes.at(allocations[0]), 0u);
  EXPECT_EQ(result->footprintBits, kMemberBits);
}

/// One member that owns several slots cannot be described by one offset, so the
/// entry refuses it instead of returning the first slot only.
TEST_F(PlanMemoryNamespaceTest, RejectsMultiBufferMember) {
  OwningOpRef<ModuleOp> module = parse(kMultiBufferMember);
  ASSERT_NE(module.get(), nullptr);
  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 1u);

  EXPECT_FALSE(
      planSubset(func, hivm::AddressSpace::UB, allocations, kBudgetBits)
          .has_value());
}

/// A regbase SIMT function sizes UB from the pass's SIMT configuration, which a
/// subset plan does not have, so the entry refuses it. The same function on a
/// non-regbase target keeps planning, which is what makes the guard a target
/// decision rather than a blanket one.
TEST_F(PlanMemoryNamespaceTest, RejectsSimtFunctionOnARegbaseTarget) {
  OwningOpRef<ModuleOp> regbase = parse(
      kSimtFunction, kFullSpec, R"(hacc.target = #hacc.target<"Ascend960">)");
  ASSERT_NE(regbase.get(), nullptr);
  func::FuncOp regbaseFunc = getSingleFunction(*regbase);
  ASSERT_NE(regbaseFunc.getOperation(), nullptr);
  SmallVector<Value> regbaseAllocations = getAllocations(regbaseFunc);
  ASSERT_EQ(regbaseAllocations.size(), 1u);

  EXPECT_FALSE(planSubset(regbaseFunc, hivm::AddressSpace::UB,
                          regbaseAllocations, kBudgetBits)
                   .has_value());
  // The guard refuses the function before the UB sizing runs, so the sizing
  // error of that path must not be reported.
  EXPECT_EQ(reportedDiagnostics, 0u);

  OwningOpRef<ModuleOp> legacy = parse(
      kSimtFunction, kFullSpec, R"(hacc.target = #hacc.target<"Ascend910B1">)");
  ASSERT_NE(legacy.get(), nullptr);
  func::FuncOp legacyFunc = getSingleFunction(*legacy);
  ASSERT_NE(legacyFunc.getOperation(), nullptr);
  SmallVector<Value> legacyAllocations = getAllocations(legacyFunc);
  ASSERT_EQ(legacyAllocations.size(), 1u);

  EXPECT_TRUE(planSubset(legacyFunc, hivm::AddressSpace::UB, legacyAllocations,
                         kBudgetBits)
                  .has_value());
}

/// Invalid function IR fails before the subset planner is entered.
TEST_F(PlanMemoryNamespaceTest, PreservesLivenessFailures) {
  auto expectFailure = [&](StringRef body, const char *message) {
    auto module = parse(body);
    ASSERT_NE(module.get(), nullptr);
    auto func = getSingleFunction(*module);
    ASSERT_NE(func.getOperation(), nullptr);
    EXPECT_DEATH_IF_SUPPORTED(localAnalysis(func).build(), message);
  };
  expectFailure(kDynamicShape, "Failed to obtain op buffer shape size");
  expectFailure(kUnknownOpOnUB, "PlanMemory Traverse IR Failed");
  expectFailure(kPreloadOutsideLoop, "preload local buffer must be inside");
}

TEST_F(PlanMemoryNamespaceTest, RejectsNegativeHardwareAlignment) {
  std::string spec = kFullSpec.str();
  constexpr char ubAlignment[] = R"("UB_ALIGN_SIZE", 256)";
  auto pos = spec.find(ubAlignment);
  ASSERT_NE(pos, std::string::npos);
  spec.replace(pos, sizeof(ubAlignment) - 1, R"("UB_ALIGN_SIZE", -8)");
  OwningOpRef<ModuleOp> module = parse(kSingleMember, spec);
  ASSERT_NE(module.get(), nullptr);

  func::FuncOp func = getSingleFunction(*module);
  ASSERT_NE(func.getOperation(), nullptr);
  SmallVector<Value> allocations = getAllocations(func);
  ASSERT_EQ(allocations.size(), 1u);
  EXPECT_FALSE(
      planSubset(func, hivm::AddressSpace::UB, allocations, kBudgetBits));
  EXPECT_EQ(reportedDiagnostics, 0u);
}

} // namespace
