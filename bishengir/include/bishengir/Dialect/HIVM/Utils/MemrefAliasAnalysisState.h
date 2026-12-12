//===- MemrefAliasAnalysisState.h - Utilities to support the HIVM dialect
//-----------*- C++-*-===//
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

#ifndef MLIR_DIALECT_HIVM_UTILS_MEMREFALIASANALYSISSTATE_H
#define MLIR_DIALECT_HIVM_UTILS_MEMREFALIASANALYSISSTATE_H

#include "bishengir/Dialect/HIVM/Utils/Utils.h"

#include "llvm/ADT/EquivalenceClasses.h"

namespace mlir {
namespace utils {
// Alias analysis of memref, greatly borrowed from OneShotAnalysisState.
class MemrefAliasAnalysisState {
public:
  explicit MemrefAliasAnalysisState(Operation *op);

  // Union the alias sets of `v1` and `v2`.
  void unionAliasSets(Value v1, Value v2);

  // Add a new entry for `v` in the `aliasInfo`
  void createAliasInfoEntry(Value v);

  void printAlias();

  bool isAlias(Value v1, Value v2);

private:
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  using EquivalenceClassRangeType = llvm::iterator_range<
      llvm::EquivalenceClasses<Value, ValueComparator>::member_iterator>;
  /// Check that aliasInfo for `v` exists and return a reference to it.
  EquivalenceClassRangeType getAliases(Value v) const;

  llvm::EquivalenceClasses<Value, ValueComparator> aliasInfo;
#else
  using EquivalenceClassRangeType = llvm::iterator_range<
      llvm::EquivalenceClasses<Value>::member_iterator>;
  /// Check that aliasInfo for `v` exists and return a reference to it.
  EquivalenceClassRangeType getAliases(Value v) const;

  llvm::EquivalenceClasses<Value> aliasInfo;
#endif
};
} // namespace utils
} // namespace mlir
#endif
