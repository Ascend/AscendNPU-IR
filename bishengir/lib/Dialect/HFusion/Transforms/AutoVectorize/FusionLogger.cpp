//===- FusionLogger.cpp - AutoVectorizeV2 fusion diagnostics --------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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

#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/FusionLogger.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/PlanContext.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

using namespace mlir;
using namespace mlir::hfusion;

namespace {

const char *describe(FusionRejectReason reason) {
  switch (reason) {
  case FusionRejectReason::GroupSizeLimit:
    return "Operation limit reached";
  case FusionRejectReason::MemrefGroup:
    return "Memref operations need separate sibling groups";
  case FusionRejectReason::StackLimit:
    return "Vector function stack limit exceeded";
  case FusionRejectReason::RankReducingWithVsstb:
    return "Group uses VSSTB and candidate reduces rank";
  case FusionRejectReason::VsstbWithRankReducing:
    return "Candidate uses VSSTB and group contains a rank-reducing operation";
  case FusionRejectReason::ShapeMismatch:
    return "Incompatible shapes";
  case FusionRejectReason::OrderingBarrier:
    return "Ordering conflict with {0}";
  case FusionRejectReason::OrderingCycle:
    return "Fusion would create an ordering cycle";
  case FusionRejectReason::TreeReductionLoop:
    return "Cannot share a tree reduction loop";
  case FusionRejectReason::SiblingDependency:
    return "Data dependency between the candidate and {0}";

  case FusionRejectReason::VsstbProducer:
    return "A VSSTB operation cannot fuse as a producer";
  case FusionRejectReason::MultipleUsers:
    return "The producer's users do not all share a fusion group";

  case FusionRejectReason::DpsInit:
    return "Producer result used as a destination operand";
  case FusionRejectReason::NestedUse:
    return "Producer result used by a nested operation";
  case FusionRejectReason::ReductionDomain:
    return "Incomplete reduction domain";
  case FusionRejectReason::TransposeConsumer:
    return "Consumer {0} is a non-VSSTB transpose";
  case FusionRejectReason::IndexingMapMismatch:
    return "Consumer {0} uses a different indexing map";
  case FusionRejectReason::ReductionBroadcast:
    return "Consumer {0} uses an unsupported broadcast of the reduction result";
  }
  llvm_unreachable("unknown fusion rejection reason");
}

std::string formatDimensions(ArrayRef<int64_t> shape) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << '[';
  llvm::interleave(
      shape, os,
      [&](int64_t dim) {
        if (ShapedType::isDynamic(dim))
          os << '?';
        else
          os << dim;
      },
      ",");
  os << ']';
  return text;
}

void printOpRef(raw_ostream &os, const PlanContext &ctx, Operation *op) {
  os << '#' << StringRef(ctx.getInfo(op).label).rsplit('-').second;
}

} // namespace

raw_ostream &FusionLogger::indentLine(unsigned extraIndent) const {
  return llvm::dbgs().indent(recordIndent + extraIndent);
}

std::string FusionLogger::formatArg(const FusedNode &group) const {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "Group=[";
  llvm::interleave(
      group.ops(), os, [&](Operation *op) { printOpRef(os, ctx, op); }, ",");
  os << ']';
  return text;
}

std::string FusionLogger::formatArg(Operation *op) const {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "Op=";
  printOpRef(os, ctx, op);
  return text;
}

void FusionLogger::reportRejection(const FusionRejection &rejection,
                                   Operation *candidate,
                                   const FusedNode *group) const {
  withDebug([&] {
    auto &os = indentLine();
    os << (group ? formatArg(*group) : "Producer fusion")
       << " rejected. Reason: ";
    const char *reason = describe(rejection.reason);
    if (rejection.relatedOp)
      os << llvm::formatv(reason, formatArg(rejection.relatedOp));
    else
      os << reason;
    os << '\n';

    if (!group)
      return;

    switch (rejection.reason) {
    case FusionRejectReason::ShapeMismatch:
      indentLine(2) << "Candidate shape: "
                    << formatDimensions(ctx.getInfo(candidate).shape)
                    << ", group leaf shape: "
                    << formatDimensions(
                           ctx.getInfo(*group->leafOps().begin()).shape)
                    << '\n';
      break;
    case FusionRejectReason::GroupSizeLimit:
      indentLine(2) << "Operation limit: " << ctx.getMaxFusedOps() << '\n';
      break;
    case FusionRejectReason::StackLimit: {
      SmallVector<Operation *> ops(group->ops().begin(), group->ops().end());
      if (!group->contains(candidate))
        ops.push_back(candidate);
      const auto &stack = ctx.stackInfo();
      indentLine(2) << "Stack slots: " << stack.compute(ops).totalSlots()
                    << " required, " << stack.getSlotLimit() << " allowed"
                    << '\n';
      break;
    }
    default:
      break;
    }
  });
}

void FusionLogger::finalPlan() const {
  withDebug([&] {
    indentLine() << "Final plan\n";
    for (const auto &opInfo : ctx.opInfos()) {
      Operation *member = opInfo.first;
      const FusedNode *group = opInfo.second.fusedNode.get();
      // Print each group once, when visiting its first member.
      if (!group || group->front() != member)
        continue;
      indentLine(2) << formatArg(*group) << " Loop=" << group->getLabel()
                    << '\n';
      for (Operation *op : group->ops()) {
        const auto &info = ctx.getInfo(op);
        indentLine(4) << formatArg(op) << " Role="
                      << (group->containsLeaf(op) ? "leaf" : "producer")
                      << " Shape=" << formatDimensions(info.shape)
                      << " TileSize=" << formatDimensions(info.tileSize)
                      << '\n';
      }
    }
  });
}
