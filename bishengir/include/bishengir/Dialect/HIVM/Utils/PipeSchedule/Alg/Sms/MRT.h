//===- MRT.h - Modulo reservation table ------------------------*- C++ -*-===//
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

#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/DDG.h"
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace bishengir::hivm::sms {
class MRT {
public:
  explicit MRT(int ii);

  int getII() const { return ii; }
  bool isParallel(const std::string &pipeline) const;
  bool isIntervalFree(int cycle, const std::string &pipeline,
                      int duration) const;
  void reserve(int cycle, const std::string &pipeline, int nodeIdx,
               int duration);
  void rebuild(int newII, const std::map<int, int> &scheduled, const DDG &ddg);

private:
  int ii;
  std::map<std::string, std::vector<int>> slots;
  std::map<std::string, std::vector<std::tuple<int, int, int>>> parallelLog;
};
} // namespace bishengir::hivm::sms
