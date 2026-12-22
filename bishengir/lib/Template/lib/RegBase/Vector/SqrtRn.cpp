//===- SqrtRn.cpp - correctly rounded f32 square root ---------------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Correctly rounded (round-to-nearest-even) f32 square root, using the
// shift-and-add algorithm from LLVM libc's generic sqrt implementation.
//
//===----------------------------------------------------------------------===//

#include "ArchDefs.h"
#include "RegBase/SimtUtils.h"
#include "Utils.h"

#if BISHENG_TPL_REGBASE

__simt_callee__ __attribute__((always_inline)) float sqrtrn_fp32(float x) {
  constexpr uint32_t QUIET_NAN_BITS = 0x7FC00000u;
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  uint32_t sign = u >> 31;
  uint32_t exp = (u >> 23) & 0xFFu;
  uint32_t frac = u & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (frac == 0 && sign == 0)
      return x;
    return __builtin_bit_cast(float, QUIET_NAN_BITS);
  }
  if (exp == 0 && frac == 0)
    return x;
  if (sign)
    return __builtin_bit_cast(float, QUIET_NAN_BITS);

  int32_t e;
  uint32_t mant;
  if (exp == 0) {
    // x = frac * 2^-149; after normalizing, x = mant * 2^(e-23) with
    // e = -126 - k.
    e = -126;
    mant = frac;
    while ((mant & (1u << 23)) == 0) {
      mant <<= 1;
      e -= 1;
    }
  } else {
    e = static_cast<int32_t>(exp) - 127;
    mant = frac | (1u << 23);
  }

  if (e & 1) {
    e -= 1;
    mant <<= 1;
  }

  uint32_t y = 1u << 23;
  uint32_t r = mant - (1u << 23);
  for (uint32_t bit = 1u << 22; bit != 0; bit >>= 1) {
    r <<= 1;
    uint32_t tmp = (y << 1) + bit;
    if (r >= tmp) {
      r -= tmp;
      y += bit;
    }
  }

  r <<= 2;
  y <<= 2;
  uint32_t tmp = y + 1;
  if (r >= tmp) {
    r -= tmp;
    y |= 2u;
  }
  if (r != 0)
    y |= 1u;

  uint32_t m = y >> 2;
  uint32_t round_bit = (y >> 1) & 1u;
  uint32_t sticky = y & 1u;
  if (round_bit && (sticky || (m & 1u)))
    m += 1;

  int32_t half = (e >= 0) ? (e >> 1) : -(((-e) + 1) >> 1);
  int32_t biased = half + 127;
  if (m >= (1u << 24)) {
    m >>= 1;
    biased += 1;
  }

  uint32_t out = (static_cast<uint32_t>(biased) << 23) | (m & 0x7FFFFFu);
  return __builtin_bit_cast(float, out);
}

template <typename TYPE>
__simt_callee__ __attribute__((always_inline)) TYPE simt_sqrtrn(TYPE src) {
  return (TYPE)sqrtrn_fp32((float)src);
}

extern "C" {
REGISTER_SIMT_OP(sqrtrn, float, float);
}

#endif // BISHENG_TPL_REGBASE
