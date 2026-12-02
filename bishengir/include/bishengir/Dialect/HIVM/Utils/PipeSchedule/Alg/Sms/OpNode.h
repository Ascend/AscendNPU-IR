//===- OpNode.h - SMS DAG node ----------------------------------*- C++ -*-===//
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

#pragma once
#include <string>

namespace bishengir::hivm::sms {
struct OpNode {
  int ordinal = 0;
  std::string name;
  std::string pipeline;
  int latency = 1;
  int issueTime = 1;
  bool isParallelUnit = false;
};
} // namespace bishengir::hivm::sms
