/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ArchDefs.h"
#include "RegBase/SimtUtils.h"
#include "Utils.h"

#if BISHENG_TPL_REGBASE
/// normalize ilogb(x), which is exponent of frexp(x), to floor(log2(abs(x)))
template <typename TYPE>
__simt_callee__ __attribute__((always_inline)) TYPE simt_ilogb(TYPE src) {
  float ln2 = 0.693147182;
  float x = (float)src;
  return (TYPE)(__floorf(__logf(__fabsf(x)) / ln2));
}

extern "C" {
REGISTER_SIMT_OP(ilogb, half, half);
REGISTER_SIMT_OP(ilogb, float, float);
}
#endif
