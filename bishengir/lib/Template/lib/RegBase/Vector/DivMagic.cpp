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
template <typename TYPE>
__aicore__ __attribute__((always_inline)) TYPE
simt_div_magic_shift(TYPE divisor) {
  int64_t log_2 = 64 - clz((uint64_t)divisor);
  int64_t cnt1 = bcnt1((uint64_t)divisor);
  return cnt1 == 1 ? log_2 - 1 : log_2;
}

template <typename TYPE>
__aicore__ __attribute__((always_inline)) TYPE simt_div_magic_mul(TYPE divisor,
                                                                  TYPE shift) {
  return (1l << 32) * ((1l << shift) - divisor) / divisor + 1;
}

// Unlike the other template SIMT entries, these two are only called from the
// scalar launch wrapper: the magic shift/multiplier is precomputed once per
// program and broadcast through shared memory. They therefore keep the aicore
// ABI instead of __simt_callee__, which would only be legal inside a SIMT
// function.
extern "C" {
__aicore__ __attribute__((always_inline)) uint32_t
_mlir_ciface_simt_div_magic_shift_uint32_t(uint32_t src) {
  return simt_div_magic_shift<uint32_t>(src);
}

__aicore__ __attribute__((always_inline)) uint32_t
_mlir_ciface_simt_div_magic_mul_uint32_t(uint32_t src1, uint32_t src2) {
  return simt_div_magic_mul<uint32_t>(src1, src2);
}
}
#endif
