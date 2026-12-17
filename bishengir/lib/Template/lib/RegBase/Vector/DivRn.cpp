//===- DivRn.cpp - correctly rounded f32 division -------------------------===//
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
// Correctly rounded (round-to-nearest-even) f32 division implemented with
// integer mantissa division, avoiding scalar FMA which is not available on
// the A5 vector core.
//
//===----------------------------------------------------------------------===//

#include "RegBase/SimtUtils.h"
#include "Utils.h"

#if BISHENG_TPL_REGBASE

__simt_callee__ __attribute__((always_inline)) float div_rn_fp32(float a,
                                                                 float b) {
  constexpr uint32_t QUIET_NAN_BITS = 0x7FC00000u;

  uint32_t ua = __builtin_bit_cast(uint32_t, a);
  uint32_t ub = __builtin_bit_cast(uint32_t, b);
  uint32_t sign = ((ua ^ ub) >> 31) << 31;
  uint32_t ea = (ua >> 23) & 0xFFu;
  uint32_t fa = ua & 0x7FFFFFu;
  uint32_t eb = (ub >> 23) & 0xFFu;
  uint32_t fb = ub & 0x7FFFFFu;

  bool nanA = (ea == 0xFFu) && (fa != 0);
  bool nanB = (eb == 0xFFu) && (fb != 0);
  bool infA = (ea == 0xFFu) && !nanA;
  bool infB = (eb == 0xFFu) && !nanB;
  bool zeroA = (ea == 0) && (fa == 0);
  bool zeroB = (eb == 0) && (fb == 0);

  if (nanA || nanB || (infA && infB) || (zeroA && zeroB))
    return __builtin_bit_cast(float, QUIET_NAN_BITS);
  if (infA || (zeroB && !zeroA))
    return __builtin_bit_cast(float, sign | 0x7F800000u);
  if (zeroA || infB)
    return __builtin_bit_cast(float, sign);

  // x = mant * 2^(exp - 23), mant in [2^23, 2^24).
  int32_t eA;
  uint32_t mA;
  if (ea == 0) {
    int32_t k = 0;
    mA = fa;
    while ((mA & 0x800000u) == 0) {
      mA <<= 1;
      ++k;
    }
    eA = -126 - k;
  } else {
    eA = static_cast<int32_t>(ea) - 127;
    mA = fa | 0x800000u;
  }
  int32_t eB;
  uint32_t mB;
  if (eb == 0) {
    int32_t k = 0;
    mB = fb;
    while ((mB & 0x800000u) == 0) {
      mB <<= 1;
      ++k;
    }
    eB = -126 - k;
  } else {
    eB = static_cast<int32_t>(eb) - 127;
    mB = fb | 0x800000u;
  }

  // value = (mA / mB) * 2^(eA - eB), mA / mB in [0.5, 2).
  bool geOne = mA >= mB;
  uint32_t shift = geOne ? 23u : 24u;
  int32_t expRes = eA - eB - (geOne ? 0 : 1);
  uint64_t num = static_cast<uint64_t>(mA) << shift;
  uint64_t q = num / mB;
  uint64_t rem = num % mB;
  int32_t biased = expRes + 127;

  if (biased >= 1) {
    // Round the 24-bit significand to nearest, ties to even.
    uint64_t twice = rem << 1;
    if (twice > mB || (twice == mB && (q & 1u)))
      ++q;
    if (q == (1ULL << 24)) {
      q >>= 1;
      ++biased;
    }
    if (biased >= 255)
      return __builtin_bit_cast(float, sign | 0x7F800000u);
    uint32_t bits = sign | (static_cast<uint32_t>(biased) << 23) |
                    (static_cast<uint32_t>(q) & 0x7FFFFFu);
    return __builtin_bit_cast(float, bits);
  }

  // Subnormal result: fraction = round((q + rem/mB) * 2^(biased - 1)).
  int32_t sh = 1 - biased;
  if (sh > 25)
    return __builtin_bit_cast(float, sign);
  uint64_t lowMask = (1ULL << sh) - 1;
  uint64_t low = q & lowMask;
  uint64_t base = q >> sh;
  uint64_t lhs = (low * mB + rem) << 1;
  uint64_t rhs = static_cast<uint64_t>(mB) << sh;
  if (lhs > rhs || (lhs == rhs && (base & 1u)))
    ++base;
  if (base >= (1ULL << 23))
    return __builtin_bit_cast(float, sign | (1u << 23));
  return __builtin_bit_cast(float, sign | static_cast<uint32_t>(base));
}

template <typename TYPE>
__simt_callee__ __attribute__((always_inline)) TYPE div_rn(TYPE a, TYPE b) {
  float res_f = div_rn_fp32(static_cast<float>(a), static_cast<float>(b));
  return static_cast<TYPE>(res_f);
}

template <typename TYPE>
__simt_callee__ __attribute__((always_inline)) TYPE
simt_divrn(const TYPE src1, const TYPE src2) {
  return div_rn<TYPE>(src1, src2);
}

extern "C" {
REGISTER_SIMT_OP2(divrn, float, float);
}
#endif // BISHENG_TPL_REGBASE
