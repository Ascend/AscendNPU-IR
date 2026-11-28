//===- InplaceReuseReachableMap.h -------------------------------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_INPLACE_REUSE_REACHABLE_MAP_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_INPLACE_REUSE_REACHABLE_MAP_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir {
namespace hivm {

/// Track components known to be reachable to MTE2 or MTE3.
class InplaceReuseReachableMap {
public:
  template <PIPE Pipe> void put(Value key) {
    key = find(key);
    if constexpr (Pipe == PIPE::PIPE_MTE3) {
      mte3Reachable.insert(key);
    } else if constexpr (Pipe == PIPE::PIPE_MTE2) {
      mte2Reachable.insert(key);
    } else {
      llvm::report_fatal_error("Unsupported pipe type");
    }
  }

  template <PIPE Pipe> bool get(Value key) {
    key = find(key);
    if constexpr (Pipe == PIPE::PIPE_MTE3) {
      return mte3Reachable.contains(key);
    } else if constexpr (Pipe == PIPE::PIPE_MTE2) {
      return mte2Reachable.contains(key);
    } else {
      llvm::report_fatal_error("Unsupported pipe type");
    }
  }

  /// Mark the component of `key` as containing a multi-buffer.
  void putMultiBuffer(Value key) { multiBufferRoots.insert(find(key)); }

  /// Return true if the component of `key` contains any buffer marked as
  /// multi-buffer.
  bool isMultiBuffer(Value key) { return multiBufferRoots.contains(find(key)); }

  void unite(Value val1, Value val2) {
    Value genRoot = find(val1);
    Value killRoot = find(val2);
    if (genRoot == killRoot)
      return;

    // Propagate reachability and remove entries for the old root.
    if (mte2Reachable.erase(killRoot))
      mte2Reachable.insert(genRoot);
    if (mte3Reachable.erase(killRoot))
      mte3Reachable.insert(genRoot);

    // propagate killRoot's multi-buffer flag to genRoot before union;
    // erase the stale non-root entry so the set only keeps roots
    if (multiBufferRoots.erase(killRoot))
      multiBufferRoots.insert(genRoot);

    parent[killRoot] = genRoot;
  }

  void clear() {
    mte3Reachable.clear();
    mte2Reachable.clear();
    parent.clear();
    multiBufferRoots.clear();
  }

private:
  DenseSet<Value> mte3Reachable;
  DenseSet<Value> mte2Reachable;

  /// Roots of components that contain at least one multi-buffer.
  DenseSet<Value> multiBufferRoots;

  DenseMap<Value, Value> parent;

  Value find(Value val) {
    auto iter = parent.find(val);
    if (iter == parent.end()) {
      return parent[val] = val;
    }
    Value p = iter->getSecond();
    if (val == p)
      return p;
    return parent[val] = find(p);
  }
};

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_INPLACE_REUSE_REACHABLE_MAP_H
