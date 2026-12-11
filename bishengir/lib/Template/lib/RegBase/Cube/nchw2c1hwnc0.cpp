//===- nchw2c1hwnc0.cpp -----------------------------------------*- C++ -*-===//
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

#include "compat/DMA/Cbuf/nchw2c1hwnc0.cpp"

#if defined(__DAV_C310__)
extern "C" {
REGISTER_NCHW2C1HWNC0(half);
REGISTER_NCHW2C1HWNC0(float);
REGISTER_NCHW2C1HWNC0(bfloat16_t);
}
#endif
