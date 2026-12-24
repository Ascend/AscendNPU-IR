//===- MemberAnalysis.h - UB member eligibility and access order --------===//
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

#ifndef BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_MEMBERANALYSIS_H
#define BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_MEMBERANALYSIS_H

#include "bishengir/Dialect/BMU/IR/BMU.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <utility>

namespace mlir {
class DominanceInfo;
namespace hivm {
class MemLivenessAnalysis;
struct OpInfo;
} // namespace hivm
} // namespace mlir

namespace mlir::hivm::bmu_plan {

using BmuPipe = ::Pipe;

/// No effects on an argument is distinct from an unanalyzable function.
struct ArgumentAccess {
  bool reads = false;
  bool writes = false;
};
/// Access facts used to lay out and order one candidate allocation.
struct MemberAccess {
  memref::AllocOp alloc;
  /// Pipe the allocation is ordered with: the pipe of the buffer's first
  /// writer.
  BmuPipe pipe{BmuPipe::PIPE_MTE2};
  /// Pipe the release is ordered with: the pipe of the buffer's last reader.
  BmuPipe freePipe{BmuPipe::PIPE_MTE2};
  /// Linear order of the first write and of the last read, from the planner's
  /// liveness analysis. They order the region allocation and the region release
  /// against the accesses of the whole group.
  int64_t firstAccess{0};
  int64_t lastAccess{0};
  bool vectorOnly;
  bool hasStoreReader;
  std::optional<std::pair<int64_t, BmuPipe>> unconditionalWriter;
};

/// Preserve the rejection reason across member and loop analysis.
enum class RejectReason {
  None,
  /// The allocation escapes its block, sits in a nested region, or is sized
  /// dynamically.
  Structural,
  /// A marked buffer whose accesses span iterations, so folding is refused.
  MultiBufferVeto,
  /// A preload buffer, which is live across scopes.
  Preload,
  /// No writer, so the allocation has no pipe to be ordered with.
  NoProducer,
  /// No reader, so the release has no point to anchor on.
  NoReader,
  /// The writer carries no pipe at all (an outlined call or an enclosing
  /// region), so the allocation cannot be ordered with it.
  UnpipedWriter,
  /// The writer is a pipe-bearing op but reports no usable pipe.
  UnlocatableWriterPipe,
  /// A reader whose pipe cannot be located, so the release cannot fence it.
  UnlocatableReaderPipe,
  /// The two arms of one `scf.if` write on different pipes and no write runs
  /// unconditionally before it, so a single allocation pipe cannot order them.
  BranchPipeConflict,
  /// The static remainder does not fit into the reserved window, so the buffer
  /// cannot be split between the ring and the window.
  SegmentInfeasible,
  LayoutUnavailable,
  IncompatibleConfig,
  /// The loop footprint leaves a single slot in the segment: the next
  /// iteration's allocation has to wait for this iteration's release, so the
  /// iterations cannot overlap either.
  SingleSlotRing,
};

// Member analysis reads the original IR and shares VF argument effects across
// candidates. Rewrite allocations and markings after analysis is complete.
class MemberAnalyzer {
public:
  /// Share function-level liveness and dominance across member analyses.
  MemberAnalyzer(MemLivenessAnalysis &liveness, DominanceInfo &dominance);

  /// Resolve one candidate without changing its original slot markings.
  std::optional<MemberAccess> analyze(memref::AllocOp alloc,
                                      RejectReason &reason);

private:
  /// The first writer's order and the pipe that orders region allocation.
  struct AllocationBoundary {
    int64_t firstAccess;
    BmuPipe pipe;
    bool vectorOnly;
    std::optional<std::pair<int64_t, BmuPipe>> unconditionalWriter;
  };

  /// The last reader's order and release pipe.
  struct ReleaseBoundary {
    int64_t lastAccess;
    BmuPipe pipe;
    bool vectorOnly;
    bool hasStoreReader;
  };

  std::optional<MemberAccess> analyzeAccesses(memref::AllocOp alloc,
                                              ArrayRef<OpOperand *> accessSites,
                                              RejectReason &reason);
  std::optional<AllocationBoundary>
  analyzeAllocationBoundary(Block *anchor, ArrayRef<Operation *> writers,
                            RejectReason &reason);
  std::optional<ReleaseBoundary>
  analyzeReleaseBoundary(ArrayRef<Operation *> readers, RejectReason &reason);

  std::optional<ArgumentAccess> getCallAccess(OpOperand &use);
  bool isRecordedWriter(Operation *op, Value root) const;
  DenseMap<Operation *, OpInfo *> opInfo;
  MemLivenessAnalysis &liveness;
  DominanceInfo &dominance;
  DenseMap<Operation *, std::optional<SmallVector<ArgumentAccess>>> vfAccesses;
};

} // namespace mlir::hivm::bmu_plan

#endif // BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_MEMBERANALYSIS_H
