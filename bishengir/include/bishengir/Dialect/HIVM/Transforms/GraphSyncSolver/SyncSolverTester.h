//===------------- SyncSolverTester.h ---- Graph Sync Solver --------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERTESTER_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERTESTER_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIR.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include <climits>
#include <deque>
#include <optional>
#include <random>

namespace mlir::hivm::syncsolver {

// NOLINTBEGIN
constexpr int max_depth = 4;
constexpr int loop_preload_max_num = 4;

constexpr int preload_shape_min_stages = 2;
constexpr int preload_shape_max_stages = 6;

constexpr int preload_shape_single = 1;
constexpr int preload_shape_nested = 2;
constexpr int preload_shape_all = preload_shape_single | preload_shape_nested;

constexpr int loop_unrolling_num = 3;
constexpr int read_write_vals_max_num = 2;
constexpr int function_blocks_max_num = 5;

constexpr int true_branch_prob_a = 1;
constexpr int true_branch_prob_b = 2;
constexpr int dead_loop_prob_a = 1;
constexpr int dead_loop_prob_b = 10;
constexpr int skip_function_block_prob_a = 1;
constexpr int skip_function_block_prob_b = 10;

constexpr int multi_function_blocks_prob_a = 1;
constexpr int multi_function_blocks_prob_b = 10;
constexpr int scope_in_prob_a = 1;
constexpr int scope_in_prob_b = 5;
constexpr int preload_loop_prob_a = 1;
constexpr int preload_loop_prob_b = 5;
constexpr int unlikely_cond_prob_a = 1;
constexpr int unlikely_cond_prob_b = 10;
constexpr int parallel_loop_prob_a = 1;
constexpr int parallel_loop_prob_b = 10;
constexpr int scope_for_loop_prob_a = 1;
constexpr int scope_for_loop_prob_b = 3;
constexpr int scope_while_loop_prob_a = 1;
constexpr int scope_while_loop_prob_b = 5;
constexpr int scope_cond_prob_a = 1;
constexpr int scope_cond_prob_b = 5;
constexpr int scope_out_prob_a = 1;
constexpr int scope_out_prob_b = 3;
// NOLINTEND

class SyncTester {

protected:
  int64_t initSeed{42};
  int numOperations{20};
  int numPointers{10};
  bool enableMultiBuffer{false};
  bool performanceOnly{false};
  bool enablePreload{true};
  int preloadMode{0};
  SyncMode syncMode{SyncMode::TEST_INTRA_CORE_MODE};
  // Solver switches the pass was given; the tester picks its own sync mode and
  // architecture, so test() only carries these over.
  SyncSolverOptions solverOptions{SyncMode::TEST_INTRA_CORE_MODE,
                                  /*isMemBasedArch=*/false,
                                  /*isRegBasedArch=*/false};
  std::unique_ptr<std::mt19937> randGenerator;
  llvm::DenseMap<Scope *, int> countersMap;

  struct PreloadBuffer {
    llvm::SmallVector<int64_t> addrs;
    int firstStage{0};
    int lastStage{0};
  };
  struct PreloadStageInfo {
    Loop *loopOp{nullptr};
    const llvm::SmallVector<PreloadBuffer> *buffers{nullptr};
    int stage{0};
  };
  std::optional<PreloadStageInfo> preloadStageInfo;

  int idx{0};
  llvm::DenseMap<CorePipeInfo,
                 std::deque<std::pair<std::pair<int, int>,
                                      std::pair<OperationBase *, int>>>>
      pipelineQue;

public:
  SyncTester(int numOperations, int numPointers, bool enableMultiBuffer,
             bool enableCrossCoreMode, const SyncSolverOptions &solverOptions,
             std::optional<int64_t> seed = {}, bool performanceOnly = false,
             int preloadMode = 0, bool enablePreload = true)
      : numOperations(numOperations), numPointers(numPointers),
        enableMultiBuffer(enableMultiBuffer), performanceOnly(performanceOnly),
        enablePreload(enablePreload), preloadMode(preloadMode),
        syncMode(enableCrossCoreMode ? SyncMode::TEST_CROSS_CORE_MODE
                                     : SyncMode::TEST_INTRA_CORE_MODE),
        solverOptions(solverOptions) {
    this->initSeed =
        seed.has_value()
            ? seed.value()
            : static_cast<unsigned>(
                  std::chrono::steady_clock::now().time_since_epoch().count());
    randGenerator = std::make_unique<std::mt19937>(this->initSeed);
  }

  virtual ~SyncTester() = default;

  // Produce a randomly generated IR (OperationBase tree) used by the tester.
  std::unique_ptr<OperationBase> getGeneratedRandomTest();

  // Simulate the synchronized IR across the tester schedules.
  llvm::LogicalResult simulate(OperationBase *funcIr);

  // Generate a full solver test, run the solver and simulate the result.
  // When performanceOnly is set, only run the solver (skip dump / verify).
  llvm::LogicalResult test();

  // Required: num_runs, init_seed, num_ops, num_ptrs, multibuffer, cross-core.
  // Optional 7th: performance-only (default 0).
  // Optional 8th: preload-mode, a mask of preload_shape_* (default 0).
  static size_t getMinOptionsNum() { return 6; }
  static size_t getMaxOptionsNum() { return 8; }

  // Helper to toggle running as test mode (external use).
  static void runTestMode(const SmallVector<int64_t> &options,
                          const SyncSolverOptions &solverOptions);

protected:
  void reset() {
    idx = 0;
    pipelineQue.clear();
    countersMap.clear();
  }

  int getRand() { return getRand(0, INT_MAX); }

  int getRand(int minNum, int maxNum) {
    return std::uniform_int_distribution<int>(minNum, maxNum)(*randGenerator);
  }

  llvm::SmallVector<int> getNDifferentRandNums(int n, int mod) {
    assert(n >= 0);
    assert(mod >= 0);
    assert(n <= mod);
    llvm::SetVector<int> ret;
    for (int j = mod - n; j < mod; ++j) {
      int candidate = getRand(0, j);
      if (ret.contains(candidate)) {
        ret.insert(j);
      } else {
        ret.insert(candidate);
      }
    }
    return ret.takeVector();
  }

  bool isTrueWithProbability(int a, int b) {
    // p = a/b
    assert(a <= b);
    int rnd = getRand();
    return (rnd % b) < a;
  }

  // Recursively create a random region body (scopes/loops/cond/rw ops).
  void generateRandTest(Scope *scopeOp, const std::vector<int> &pointerOps,
                        const llvm::SmallVector<hivm::PIPE> &pipesVec,
                        int &remOpNum, int depth, Scope *counterScope = nullptr,
                        std::optional<hivm::TCoreType> scopeCoreType = {});

  void generatePreloadLoop(Scope *scopeOp, const std::vector<int> &pointerOps,
                           const llvm::SmallVector<hivm::PIPE> &pipesVec,
                           int &remOpNum, int depth);

  llvm::SmallVector<PreloadBuffer>
  buildPreloadBuffers(const std::vector<int> &pointerOps, int numStages);

  bool generatePreloadStageOp(Scope *scopeOp,
                              const llvm::SmallVector<hivm::PIPE> &pipesVec,
                              int &remOpNum, Scope *counterScope,
                              hivm::TCoreType coreType);

  // Walk the generated IR and populate pipeline queues for simulation.
  virtual void fillPipelines(OperationBase *op, Scope *counterScope = nullptr);

  // Simulate execution of queued pipeline operations, checking for memory/sync
  // conflicts.
  virtual llvm::LogicalResult runSimulation(int runId, bool debugPrint = false);
};

} // namespace mlir::hivm::syncsolver
#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERTESTER_H
