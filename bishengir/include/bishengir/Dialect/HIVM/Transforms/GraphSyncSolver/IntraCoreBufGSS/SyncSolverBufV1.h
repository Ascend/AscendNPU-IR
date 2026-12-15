//===--------- SyncSolverBufV1.h ---- Buffer Sync Solver ------------------===//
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
//
// Intra-core buffer sync solver. Cross-pipe hazard endpoints share a buffer
// ID so a consumer GET can wait for the producer RLS.
//
// Shares IR, conflict analysis, translation and code generation with the
// event and cross-core solvers in GraphSyncSolver.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV1_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV1_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufBase.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <memory>
#include <optional>
#include <tuple>

namespace mlir::hivm::syncsolver {

// A cross-pipe memory hazard. The producer access must retire before the
// consumer access starts. Loop-carried hazards retain their brackets because
// a relay through other hazards may change the iteration distance.
struct BufHazard {
  Occurrence *prodOcc{nullptr};
  Occurrence *consOcc{nullptr};
  hivm::PIPE prodPipe{hivm::PIPE::PIPE_UNASSIGNED};
  hivm::PIPE consPipe{hivm::PIPE::PIPE_UNASSIGNED};
  // Number of per-slot IDs selected using the multibuffer loop counter.
  int64_t slotNum{1};
  Loop *multibufferLoop{nullptr};
  // Group the producer with mode 0 consumers for ID allocation only.
  bool mode0Producer{false};
  // A loop-carried hazard, excluded from transitive reduction and relay paths.
  bool isBackward{false};
};

// All hazards touching one underlying allocation.
struct BufGroup {
  const void *bufferKey{nullptr};
  llvm::SmallVector<BufHazard> hazards;
  // Loop-carried hazards allow producer and consumer sides to share IDs.
  bool loopCarried{false};
  // GCD of the rotation periods selected for the group's carried edges.
  // A period must put colliding iterations in the same slot. INT64_MAX
  // denotes an unconstrained group.
  int64_t slotLimit{INT64_MAX};
};

// V1 assigns one ID list per component. Separate components can reuse an
// ID only when they have no operation in common.
class BufIdSolver {
public:
  // Hardware buf_IDs are the fixed range [0, 31].
  static constexpr int64_t kMaxBufIds = 32;

  void reset() { liveAnchors.clear(); }

  bool overlaps(int64_t bufId, OperationBase *anchor) const {
    auto it = liveAnchors.find(bufId);
    if (it == liveAnchors.end())
      return false;
    return llvm::is_contained(it->second, anchor);
  }

  // Choose the lowest ID free at every anchor in the component. When
  // sharing is disabled, only IDs unused by other components are eligible.
  std::optional<int64_t>
  allocateForAnchors(const llvm::SmallVector<OperationBase *> &anchors,
                     bool allowIdSharing) {
    for (int64_t bufId = 0; bufId < kMaxBufIds; ++bufId) {
      auto it = liveAnchors.find(bufId);
      if (!allowIdSharing && it != liveAnchors.end() && !it->second.empty())
        continue;
      bool ok = true;
      for (auto *anchor : anchors) {
        if (overlaps(bufId, anchor)) {
          ok = false;
          break;
        }
      }
      if (!ok)
        continue;
      for (auto *anchor : anchors)
        liveAnchors[bufId].push_back(anchor);
      return bufId;
    }
    return std::nullopt;
  }

  int64_t getMaxBufIds() const { return kMaxBufIds; }

private:
  llvm::DenseMap<int64_t, llvm::SmallVector<OperationBase *, 4>> liveAnchors;
};

class SyncSolverBufV1 : public SyncSolverBufBase {
public:
  using SyncSolverBufBase::SyncSolverBufBase;

  // Select buffer pairs, falling back to all-pipe barriers on ID exhaustion.
  void solveBuf() override;

  // Count brackets before optional merging in code generation.
  int64_t getNumBrackets() const { return numBrackets; }
  bool hasBrackets() const { return numBrackets > 0; }

protected:
  void reset(bool resetEventIdRanOutOpts = false) override;

  void processConflict(Occurrence *occ1, Occurrence *occ2, RWOperation *rwOp1,
                       RWOperation *rwOp2, bool isUseless) override;

private:
  // Buffer-group keys for one conflicting MemInfo pair. For real IR this is
  // the single stable identity of the underlying allocation (shared by every
  // subview / pointer cast). For random-tester MemInfos, which carry no IR
  // identity, it is one key per concretely colliding address — grouping by
  // the shared address keeps the key independent of the conflict direction
  // (a forward P->C edge and its loop-carried C->P counterpart must land in
  // the same group, or the carried constraint is lost).
  static llvm::SmallVector<const void *> getBufferKeys(const MemInfo *memInfo1,
                                                       const MemInfo *memInfo2);

  // Get (creating on first use) the group for one buffer key.
  BufGroup *getOrCreateGroup(const void *key);

  // Multibuffer candidate for one conflicting pair: the multibuffer scope's
  // unroll depth raised by the address-rotation periods of both sides. Also
  // reports the driving loop (nullptr when no multibuffer scope exists).
  int64_t candidateSlotNum(RWOperation *rwOp1, RWOperation *rwOp2,
                           const MemInfo *memInfo1, const MemInfo *memInfo2,
                           Loop *&mbLoop);

  // Largest id-rotation period N <= candidate such that every collision
  // between the two MemInfos is between iterations in the same phase class
  // mod N (checked over the lcm window, mirroring
  // SyncSolverBase::getMultiBufferEventIdNum). A consumer's mode0 get
  // only joins same-id releases, so a collision at iterations i, j with
  // i != j (mod N) could never be ordered by the rotation; the group must
  // then use a smaller (ultimately single-slot) period.
  int64_t validateSlotNum(RWOperation *rwOp1, RWOperation *rwOp2,
                          const MemInfo *memInfo1, const MemInfo *memInfo2,
                          int64_t candidate);

  // Record one hazard per buffer group for a conflicting RW-op pair.
  void recordHazard(Occurrence *occ1, Occurrence *occ2, RWOperation *rwOp1,
                    RWOperation *rwOp2, CorePipeInfo corePipeSrc,
                    CorePipeInfo corePipeDst, bool isBackward = false);

  // Mark groups touched by a backward edge and fold in its rotation limit.
  void markLoopCarried(RWOperation *rwOp1, RWOperation *rwOp2);

  // Emit (once per anchor/pipe) a pipe_barrier before the given occurrence.
  void emitPipeBarrier(Occurrence *beforeOcc, hivm::PIPE pipe,
                       hivm::TCoreType coreType);

  // Assign IDs to hazard components and record their conflict pairs.
  // Return false if the buffer ID pool is exhausted.
  bool allocateBufferPairs();

  BufIdSolver bufIdSolver;

  llvm::SmallVector<std::unique_ptr<BufGroup>> bufGroups;
  llvm::DenseMap<const void *, int64_t> bufGroupIndex;

  int64_t numBrackets{0};
  // Deduplicate barriers by anchor and pipe.
  llvm::DenseSet<std::pair<OperationBase *, hivm::PIPE>> emittedBarriers;
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV1_H
