//===- InjectIRInstrumentation.h - Pass-based IR injection -----*- C++ -*-===//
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
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TRANSFORMS_INJECTIRINSTRUMENTATION_H
#define BISHENGIR_TRANSFORMS_INJECTIRINSTRUMENTATION_H

#include "mlir/Pass/PassInstrumentation.h"

#include <string>
#include <utility>

namespace bishengir {

/// Replaces the current module from a file before or after a selected pass.
/// Injection specifications use the format: pass-id@file-path.
class InjectIRInstrumentation : public mlir::PassInstrumentation {
public:
  InjectIRInstrumentation(bool printPassId, std::string injectIrBefore,
                          std::string injectIrAfter)
      : printPassId(printPassId),
        injectIrBefore(std::move(injectIrBefore)),
        injectIrAfter(std::move(injectIrAfter)) {}

  void runBeforePass(mlir::Pass *pass, mlir::Operation *op) override;
  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override;

private:
  bool printPassId;
  std::string injectIrBefore;
  std::string injectIrAfter;
};

} // namespace bishengir

#endif // BISHENGIR_TRANSFORMS_INJECTIRINSTRUMENTATION_H
