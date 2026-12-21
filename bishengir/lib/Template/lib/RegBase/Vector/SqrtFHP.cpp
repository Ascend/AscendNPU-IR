//===- SqrtFHP.cpp - correctly rounded (vector) f32 square root ----------===//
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
// Vector (64-lane) correctly rounded f32 square root, symmetric to
// vdiv_float_hp in Vdiv.cpp:
//
//   q = vsqrt(x)          // <= 1 ulp off
//   r = fma(q, q, -x)     // exact residual
//   pick q-1ulp / q / q+1ulp with the minimal |r| (ties -> even mantissa)
//
// Inputs below 2^-100 are scaled by 2^100 before the correction (the residual
// would otherwise be subnormal) and scaled back by 2^-50. This includes
// subnormal inputs, which are handled exactly like small normals.
//
//===----------------------------------------------------------------------===//

#include "ArchDefs.h"
#include "RegBase/VecUtils.h"
#include "Utils.h"
#if BISHENG_TPL_REGBASE

__aiv__ __attribute__((always_inline)) vector_f32
vsqrt_float_hp(vector_f32 src0, ave_preg preg) {
  // 2^-100, 2^100 and 2^-50, rounded to f32.
  constexpr float SMALL_THRESHOLD = 7.888609052e-31f;
  constexpr float SCALE_UP = 1.267650600e+30f;
  constexpr float SCALE_DOWN = 8.881784197e-16f;
  constexpr float MAX_FLOAT = 3.4028234e+38f;

  vector_bool mask = convertAVEPregToVecBool(preg);
  vector_bool smallCmp, applyCmp, positiveCmp, finiteCmp;
  vector_bool cmpMask, eqMask, tieMask, takeMask, evenMask;

  VectorReg<float> base, work, z, zPre, zNext;
  VectorReg<float> negWork, r, rPre, rNext, out;
  VectorReg<uint32_t> one, parity;

  // Fallback for inputs the correction does not handle: zero, negative, NaN
  // and inf.
  vsqrt(base, src0, mask, MODE_ZEROING);

  // x < 2^-100: scale up so that x - q*q does not fall into the subnormal
  // range. Note that SCALE_UP * x may overflow for the non-scaled lanes; the
  // select discards those values.
  vcmps_lt(smallCmp, src0, SMALL_THRESHOLD, mask);
  vmuls(work, src0, SCALE_UP, mask, MODE_ZEROING);
  vsel(work, work, src0, smallCmp);

  vsqrt(z, work, mask, MODE_ZEROING);
  vmuls(negWork, work, -1.0f, mask, MODE_ZEROING);

  vadds((VectorReg<int32_t> &)zPre, (VectorReg<int32_t> &)z, -1, mask,
        MODE_ZEROING);
  vadds((VectorReg<int32_t> &)zNext, (VectorReg<int32_t> &)z, 1, mask,
        MODE_ZEROING);

  // r = q*q - x (= -residual); only |r| is used.
  r = negWork;
  vmula(r, z, z, mask, MODE_ZEROING);
  rPre = negWork;
  vmula(rPre, zPre, zPre, mask, MODE_ZEROING);
  rNext = negWork;
  vmula(rNext, zNext, zNext, mask, MODE_ZEROING);
  vabs(r, r, mask, MODE_ZEROING);
  vabs(rPre, rPre, mask, MODE_ZEROING);
  vabs(rNext, rNext, mask, MODE_ZEROING);

  vdup(one, 1u, mask, MODE_ZEROING);

  // Prefer z over z-1ulp if its residual is strictly smaller, or equal and
  // the candidate's mantissa is even (round-to-nearest-even).
  vcmp_lt(cmpMask, rPre, r, mask);
  vcmp_eq(eqMask, rPre, r, mask);
  vand(parity, (VectorReg<uint32_t> &)zPre, one, mask, MODE_ZEROING);
  vcmps_eq(evenMask, parity, 0u, mask);
  pand(tieMask, eqMask, evenMask, mask);
  por(takeMask, cmpMask, tieMask, mask);
  vsel(r, rPre, r, takeMask);
  vsel(z, zPre, z, takeMask);

  // Same for z+1ulp.
  vcmp_lt(cmpMask, rNext, r, mask);
  vcmp_eq(eqMask, rNext, r, mask);
  vand(parity, (VectorReg<uint32_t> &)zNext, one, mask, MODE_ZEROING);
  vcmps_eq(evenMask, parity, 0u, mask);
  pand(tieMask, eqMask, evenMask, mask);
  por(takeMask, cmpMask, tieMask, mask);
  vsel(z, zNext, z, takeMask);

  // Undo the scaling of the small-input path.
  vmuls(out, z, SCALE_DOWN, mask, MODE_ZEROING);
  vsel(out, out, z, smallCmp);

  // Only positive finite values use the corrected result.
  vcmps_gt(positiveCmp, src0, 0.0f, mask);
  vcmps_le(finiteCmp, src0, MAX_FLOAT, mask);
  pand(applyCmp, positiveCmp, finiteCmp, mask);
  vsel(out, out, base, applyCmp);
  return out;
}

extern "C" {
__aiv__ __attribute__((always_inline)) vector_f32
_mlir_ciface_vsqrtfhp_float(vector_f32 src0, ave_preg mask) {
  return vsqrt_float_hp(src0, mask);
}
}

#endif // BISHENG_TPL_REGBASE
