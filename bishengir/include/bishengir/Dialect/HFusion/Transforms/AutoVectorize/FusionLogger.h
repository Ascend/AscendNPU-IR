//===- FusionLogger.h - AutoVectorizeV2 fusion diagnostics ------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONLOGGER_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONLOGGER_H

#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SaveAndRestore.h"
#include <string>

namespace mlir {
class Operation;

namespace hfusion {
class FusedNode;
class PlanContext;
struct FusionRejection;

/// Print a human-readable trace of each AV2 fusion planning attempt with
/// `-debug-only=av2-fusion-debug`. The final plan describes the proposed
/// groups and tile sizes before transform emission and application.
class FusionLogger {
public:
  explicit FusionLogger(const PlanContext &ctx) : ctx(ctx) {}

  FusionLogger(const FusionLogger &) = delete;
  FusionLogger &operator=(const FusionLogger &) = delete;

  static void reportAttemptResult(unsigned attempt,
                                  const llvm::Twine &message) {
    withDebug([&] {
      llvm::dbgs() << "Attempt #" << attempt << ' ' << message << '\n';
    });
  }

  // Print the fusion groups and planned tile sizes.
  void finalPlan() const;

  // Print a formatted message at the current indentation level.
  template <typename... Args>
  void dump(const char *format, const Args &...args) const {
    withDebug([&] {
      indentLine() << llvm::formatv(format, formatArg(args)...) << '\n';
    });
  }

  // Explain why fusion was rejected.
  void reportRejection(const FusionRejection &rejection, Operation *candidate,
                       const FusedNode *group = nullptr) const;

  // Indent by two spaces. The RAII guard restores the previous indentation.
  [[nodiscard]] llvm::SaveAndRestore<unsigned> indent() {
    return {recordIndent, recordIndent + 2};
  }

private:
  // Run `fn` only when fusion tracing is enabled.
  template <typename Fn> static void withDebug(Fn &&fn) {
    DEBUG_WITH_TYPE("av2-fusion-debug", fn());
  }

  llvm::raw_ostream &indentLine(unsigned extraIndent = 0) const;

  // Format operations and groups for the trace.
  std::string formatArg(const FusedNode &group) const;
  std::string formatArg(Operation *op) const;
  template <typename T> const T &formatArg(const T &arg) const { return arg; }

  const PlanContext &ctx;
  unsigned recordIndent = 0;
};

} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSIONLOGGER_H
