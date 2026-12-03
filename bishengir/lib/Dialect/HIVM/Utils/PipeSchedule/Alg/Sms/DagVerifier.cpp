//===- DagVerifier.cpp - SMS DAG validation ------------------------------===//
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

#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/DagVerifier.h"
#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/AsapAlap.h"

#include <set>
#include <string>

namespace bishengir::hivm::sms {

VerifyResult verifyDag(const DDG &ddg) {
  static const std::set<std::string> validPipelines{
      "cube", "vector", "vector1", "vector2",
      "mte1", "mte2",   "mte3",    "fixpipe"};
  if (ddg.size() == 0)
    return {false, "DDG must not be empty"};

  for (int i = 0; i < ddg.size(); ++i) {
    const OpNode &node = ddg.getNodes()[i];
    if (!validPipelines.count(node.pipeline))
      return {false, "node " + std::to_string(i) + " has invalid pipeline '" +
                         node.pipeline + "'"};
    if (node.latency <= 0)
      return {false, "node " + std::to_string(i) + " has non-positive latency"};
    if (node.issueTime <= 0)
      return {false,
              "node " + std::to_string(i) + " has non-positive issueTime"};
  }

  if (topoOrder(ddg).size() != static_cast<size_t>(ddg.size()))
    return {false, "DDG contains a cycle"};
  return {true, {}};
}

} // namespace bishengir::hivm::sms
