//===- Fixpipe.cpp ----------------------------------------------*- C++ -*-===//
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

#include "compat/Fixpipe/Fixpipe.cpp"
#include "ArchDefs.h"

// The included file closes its own extern "C" block, so everything registered
// below needs its own. These are _mlir_ciface_* entry points the conversion
// calls by name; without C linkage they are emitted mangled and no kernel can
// resolve them.
extern "C" {

//===-------------------------------------------------------------------===//
// fixpipe, 4 dim to 2 dim, nz2nd
//===-------------------------------------------------------------------===//

REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, bfloat16_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, float, nz2nd, TransformMode::NZ_2_ND);

REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, int32_t, nz2nd, TransformMode::NZ_2_ND);

//===-------------------------------------------------------------------===//
// fixpipe, 5 dim to 3 dim, nz2nd (batched via ND_PARA)
//===-------------------------------------------------------------------===//

REGISTE_FIXPIPE(cc, ubuf, 5, 3, float, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 5, 3, float, bfloat16_t, nz2nd,
                TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 5, 3, float, float, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, ubuf, 5, 3, int32_t, int32_t, nz2nd,
                TransformMode::NZ_2_ND);

#if BISHENG_TPL_REGBASE
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, bfloat16_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, float, nz2nd, TransformMode::NZ_2_ND);

REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, int32_t, nz2nd, TransformMode::NZ_2_ND);

REGISTE_FIXPIPE_DUAL(cc, ubuf, 5, 3, float, half, nz2nd,
                     TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 5, 3, float, bfloat16_t, nz2nd,
                     TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 5, 3, float, float, nz2nd,
                     TransformMode::NZ_2_ND);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 5, 3, int32_t, int32_t, nz2nd,
                     TransformMode::NZ_2_ND);

REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, bfloat16_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, int8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, uint8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, float, float, nz2dn, TransformMode::NZ_2_DN);

REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, int8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, uint8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 2, int32_t, int32_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, bfloat16_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, float, nz2nd, TransformMode::NZ_2_ND);

REGISTE_FIXPIPE(cc, cbuf, 4, 2, int32_t, half, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, int32_t, int8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, int32_t, uint8_t, nz2nd, TransformMode::NZ_2_ND);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, int32_t, int32_t, nz2nd, TransformMode::NZ_2_ND);

//===-------------------------------------------------------------------===//
// fixpipe, 2 dim to 2 dim, nz2nz normal
//===-------------------------------------------------------------------===//
REGISTE_FIXPIPE(cc, ubuf, 2, 2, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, ubuf, 2, 2, float, bfloat16_t, normal, TransformMode::NORMAL);

REGISTE_FIXPIPE_DUAL(cc, ubuf, 2, 2, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 2, 2, float, bfloat16_t, normal, TransformMode::NORMAL);

REGISTE_FIXPIPE(cc, cbuf, 2, 2, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, cbuf, 2, 2, float, bfloat16_t, normal, TransformMode::NORMAL);

//===-------------------------------------------------------------------===//
// fixpipe, 4 dim to 4 dim, nz2nz normal
//===-------------------------------------------------------------------===//
REGISTE_FIXPIPE(cc, gm, 4, 4, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, gm, 4, 4, float, bfloat16_t, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, gm, 4, 4, float, float, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, gm, 4, 4, int32_t, int32_t, normal, TransformMode::NORMAL);

REGISTE_FIXPIPE(cc, ubuf, 4, 4, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, ubuf, 4, 4, float, bfloat16_t, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, ubuf, 4, 4, float, float, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, ubuf, 4, 4, int32_t, int32_t, normal,
                TransformMode::NORMAL);

// Quantized NZ16 uses the compatibility path: two SINGLE sub-block sends.
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 4, float, half, normal,
                     TransformMode::NORMAL);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 4, float, float, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE_DUAL(cc, ubuf, 4, 4, int32_t, int32_t, normal, TransformMode::NORMAL);

REGISTE_FIXPIPE(cc, cbuf, 4, 4, float, half, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, cbuf, 4, 4, float, bfloat16_t, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, cbuf, 4, 4, float, float, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, cbuf, 4, 4, int32_t, int32_t, normal, TransformMode::NORMAL);
REGISTE_FIXPIPE(cc, cbuf, 4, 4, int32_t, int8_t, normal, TransformMode::NORMAL);

//===-------------------------------------------------------------------===//
// fixpipe, 4 dim to 2 dim, nz2dn
//===-------------------------------------------------------------------===//
REGISTE_FIXPIPE(cc, gm, 4, 2, float, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, gm, 4, 2, float, bfloat16_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, gm, 4, 2, float, float, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, gm, 4, 2, int32_t, int32_t, nz2dn, TransformMode::NZ_2_DN);

REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, bfloat16_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, int8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, uint8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, float, float, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, int8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, uint8_t, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, ubuf, 4, 2, int32_t, int32_t, nz2dn, TransformMode::NZ_2_DN);

REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, half, nz2dn, TransformMode::NZ_2_DN);
REGISTE_FIXPIPE(cc, cbuf, 4, 2, float, bfloat16_t, nz2dn, TransformMode::NZ_2_DN);
#endif // BISHENG_TPL_REGBASE

} // extern "C"
