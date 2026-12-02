//===- AsapAlap.h - ASAP, ALAP, and mobility analyses ----------*- C++ -*-===//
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
#include <vector>

namespace bishengir::hivm::sms {
std::vector<int> topoOrder(const DDG &ddg);
std::vector<int> computeASAP(const DDG &ddg);
std::vector<int> computeALAP(const DDG &ddg, int horizon);
std::vector<int> computeMOV(const std::vector<int> &asap,
                            const std::vector<int> &alap);
} // namespace bishengir::hivm::sms
