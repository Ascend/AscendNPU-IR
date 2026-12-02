//===- DDG.cpp - SMS data dependence graph -------------------------------===//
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

#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/DDG.h"

#include <cassert>
#include <utility>

namespace bishengir::hivm::sms {

void DDG::addNode(OpNode node) {
  nodes.push_back(std::move(node));
  preds.emplace_back();
  succs.emplace_back();
  inEdges.emplace_back();
  outEdges.emplace_back();
}

void DDG::addEdge(int src, int dst) {
  assert(src >= 0 && src < size() && "source index outside DDG");
  assert(dst >= 0 && dst < size() && "destination index outside DDG");
  DDGEdge edge{src, dst, nodes[src].latency};
  edges.push_back(edge);
  preds[dst].push_back(src);
  succs[src].push_back(dst);
  inEdges[dst].push_back(edge);
  outEdges[src].push_back(edge);
}

void DDG::refreshEdgeLatencies() {
  for (DDGEdge &edge : edges)
    edge.latency = nodes[edge.src].latency;
  for (auto &perNode : inEdges)
    for (DDGEdge &edge : perNode)
      edge.latency = nodes[edge.src].latency;
  for (auto &perNode : outEdges)
    for (DDGEdge &edge : perNode)
      edge.latency = nodes[edge.src].latency;
}

void DDG::clearEdges() {
  edges.clear();
  for (auto &pred : preds)
    pred.clear();
  for (auto &succ : succs)
    succ.clear();
  for (auto &in : inEdges)
    in.clear();
  for (auto &out : outEdges)
    out.clear();
}

} // namespace bishengir::hivm::sms
