//===- SsaOrderingRule.cpp - SSA use-def ordering rule --*- C++
//-*-===//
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Ordering/Rule/SsaOrderingRule.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"

using namespace mlir;

namespace mlir {
namespace hfusion {

void SsaOrderingRule::apply(Block *block, map &edges) const {
  for (auto &op : block->getOperations())
    for (Operation *user : op.getUsers())
      if (Operation *ancestor = block->findAncestorOpInBlock(*user)) {
        edges[&op].down.insert(ancestor);
        edges[ancestor].up.insert(&op);
      }
}

} // namespace hfusion
} // namespace mlir
