//===- RegisterEverything.cpp - API to register all dialects/passes -------===//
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

#include "bishengir-c/RegisterEverything.h"
#include "mlir/Bindings/Python/PybindAdaptors.h"

PYBIND11_MODULE(_bishengirRegisterEverything, m) {
  m.doc() =
      "BiShengIR All Upstream Dialects, Extensions and Passes Registration";

  // Register the BiShengIR dialects of a Context.  `_site_initialize_0.py`
  // calls this through its `context_init_hook` on every Context creation.
  m.def("_register_dialects",
        [](MlirContext context) { bishengirRegisterAllDialects(context); });

  // Dialects are registered automatically on every Context via
  // `_site_initialize_0.py`; keep `register_dialects` as a no-op for legacy
  // callers so extensions are not applied twice to the same Context.
  m.def("register_dialects", [](MlirContext) {});

  // Register all passes on load.  The Python import machinery guarantees this
  // runs once per process.
  bishengirRegisterAllPasses();
}
