//===- VFUnionFind.h ------------------------------------------------------===//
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

#ifndef BISHENGIR_DIALECT_ANALYSIS_VFFUSION_UNION_FIND_H
#define BISHENGIR_DIALECT_ANALYSIS_VFFUSION_UNION_FIND_H

#include "bishengir/Dialect/Utils/UnionFind.h"
#include "mlir/IR/Operation.h"

namespace mlir {
namespace analysis {

// TODO: refactor VFUnionFind to be template so that it can be specified for
// each fusion kind
class VFUnionFind : public UnionFindBase {
public:
  VFUnionFind() = default;
  explicit VFUnionFind(ArrayRef<Operation *> opsInBlock);

  // get the number of nodes of a union only count the outtermost layer
  size_t getSizeUnion(int x);

  // get the number of nodes of a union including the operations inside of its
  // region
  size_t getTotalSizeUnion(int x);

  // get max index from union index
  size_t getMaxIndexUnion(int x);

  // Get the member element indices of the union containing x, so callers can
  // enumerate a union's members without scanning every element.
  const SmallVector<int> &getMembersUnion(int x);

  // check if two nodes are connected
  bool isConnected(int x, int y);

  // return false if it has been fused.
  bool join(int a, int b) override;

  // shouldn't allocate any new indices.
  void allocateMinimum(size_t n) override;

protected:
  SmallVector<size_t> totalSize;

private:
  SmallVector<size_t> maxIndex;
  // Member element indices per representative root.
  SmallVector<SmallVector<int>> unionMembers;
};

} // namespace analysis
} // namespace mlir
#endif
