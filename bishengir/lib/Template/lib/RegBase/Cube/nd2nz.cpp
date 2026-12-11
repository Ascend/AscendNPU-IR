//===- nd2nz.cpp ------------------------------------------------*- C++ -*-===//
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

#include "compat/DMA/Cbuf/nd2nz.cpp"

extern "C" {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_ND2NZ(gm, cbuf, 2, 4, hifloat8_t);
#endif
DECLARE_ND2NZ(gm, cbuf, 2, 4, float8_e4m3_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, float8_e5m2_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, hifloat8_t);
#endif
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, float8_e4m3_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, float8_e5m2_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_ND2NZ(gm, cbuf, 2, 4, hifloat8_t);
#endif
REGISTE_ND2NZ(gm, cbuf, 2, 4, float8_e4m3_t);
REGISTE_ND2NZ(gm, cbuf, 2, 4, float8_e5m2_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, hifloat8_t);
#endif
REGISTE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, float8_e4m3_t);
REGISTE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, float8_e5m2_t);
}
