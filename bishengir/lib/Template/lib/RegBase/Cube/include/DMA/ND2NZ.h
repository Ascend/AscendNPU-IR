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

#ifndef HIVM_MLIR_TEMPLATE_ND2NZ_UTILS_H
#define HIVM_MLIR_TEMPLATE_ND2NZ_UTILS_H
#include "ArchDefs.h"
#include "Utils.h"

constexpr int32_t MAX_LEN_UNIT16 = 65535;

template <typename T> struct nd2nz_intrin_args {
  __cbuf__ T *dst_ptr;
  __gm__ T *src_ptr;
  uint8_t sid;
  uint16_t ndNum;
  uint16_t nValue;
  uint16_t dValue;
  uint16_t srcNdMatrixStride;
  uint16_t srcDValue;
  uint16_t dstNzC0Stride;
  uint16_t dstNzNStride;
  uint16_t dstNzMatrixStride;
  uint16_t c0Size;
  // The MTE2 descriptor's cache control field, passed through from the op
  // rather than interpreted.  0 and 1 are what the vector copies use for
  // EvictFirst and EvictLast; the field is wider than that and the rest of it
  // is what a matmul needs to keep a streamed-once operand out of L2.
  uint8_t l2CacheCtrlMode;
};

#if BISHENG_TPL_HAS_MTE2_NZ_PARA_MULTI_ND2NZ
template <typename T, bool PreAllocation = false>
__aicore__ __attribute__((always_inline)) void
copy_gm_to_cbuf_intrin_core(nd2nz_intrin_args<T> args) {
  // c0Size is already elements per C0, so an element count converts to C0
  // blocks by dividing by it alone; the sibling dstNzC0Stride/dstNzNStride
  // fields use that same convention. Both matrix strides only reach the
  // hardware when ndNum > 1, so a wrong scale here stays invisible until a
  // batched load asks for the second matrix.
  uint64_t config = ((uint64_t)args.ndNum) |
                    ((uint64_t)args.dstNzNStride) << 16 |
                    ((uint64_t)args.dstNzC0Stride) << 32 |
                    ((uint64_t)(args.dstNzMatrixStride / args.c0Size)) << 48;
  INTRINSIC(set_mte2_nz_para, config);
  INTRINSIC(copy_gm_to_cbuf_multi_nd2nz, args.dst_ptr, args.src_ptr,
            /*uint8_t sid*/ args.sid,
            /*uint64_t loop1_src_stride*/ args.srcDValue * sizeof(T),
            /*uint8_t l2_cache_ctrl_mode*/ args.l2CacheCtrlMode, args.nValue,
            args.dValue,
            // Bytes, like loop1_src_stride above.
            args.srcNdMatrixStride * sizeof(T),
            /*bool smallc0_en*/ false
#if BISHENG_TPL_HAS_DMA_PRE_ALLOCATION
            ,
            // The 920r1 overload adds a trailing pre_allocation selector.
            /*bool pre_allocation*/ PreAllocation
#endif
  );
}
#else
template <typename T, bool PreAllocation = false>
__aicore__ __attribute__((always_inline)) void
copy_gm_to_cbuf_intrin_core(nd2nz_intrin_args<T> args) {
  if constexpr (sizeof(T) == 1) {
    INTRINSIC(copy_gm_to_cbuf_multi_nd2nz_b8, args.dst_ptr, args.src_ptr,
              args.sid, args.ndNum, args.nValue, args.dValue,
              args.srcNdMatrixStride, args.srcDValue, args.dstNzC0Stride,
              args.dstNzNStride, args.dstNzMatrixStride);
  } else if constexpr (sizeof(T) == 2) {
    INTRINSIC(copy_gm_to_cbuf_multi_nd2nz_b16, args.dst_ptr, args.src_ptr,
              args.sid, args.ndNum, args.nValue, args.dValue,
              args.srcNdMatrixStride, args.srcDValue, args.dstNzC0Stride,
              args.dstNzNStride, args.dstNzMatrixStride);
  } else if constexpr (sizeof(T) == 4) {
    INTRINSIC(copy_gm_to_cbuf_multi_nd2nz_b32s, args.dst_ptr, args.src_ptr,
              args.sid, args.ndNum, args.nValue, args.dValue,
              args.srcNdMatrixStride, args.srcDValue, args.dstNzC0Stride,
              args.dstNzNStride, args.dstNzMatrixStride);
  } else {
    static_assert("nd2nz unsupport this data type");
  }
}
#endif

#define DECLARE_ND2NZ(src_scope, dst_scope, src_dim, dst_dim, type)            \
  __aicore__ __attribute__((always_inline)) void _mlir_ciface_nd2nz_##type(    \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst, int32_t l2_cache_mode)

#define REGISTE_ND2NZ(src_scope, dst_scope, src_dim, dst_dim, type)            \
  DECLARE_ND2NZ(src_scope, dst_scope, src_dim, dst_dim, type) {                \
    copy_##src_scope##_to_##dst_scope##_multi_nd2nz_core<type, false>(         \
        src, dst, l2_cache_mode);                                              \
  }

#define DECLARE_ND2NZ_BATCH(src_scope, dst_scope, src_dim, dst_dim, type)      \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_nd2nz_batch_##type(                                             \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst, int32_t l2_cache_mode)

#define REGISTE_ND2NZ_BATCH(src_scope, dst_scope, src_dim, dst_dim, type)      \
  DECLARE_ND2NZ_BATCH(src_scope, dst_scope, src_dim, dst_dim, type) {          \
    copy_##src_scope##_to_##dst_scope##_batch_nd2nz_core<type>(src, dst,       \
                                                               l2_cache_mode); \
  }

#define DECLARE_ND2NZ_FORBIAS(src_scope, dst_scope, src_dim, dst_dim, type)    \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_nd2nz_forbias_##type(                                           \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst, int32_t l2_cache_mode)

#define REGISTE_ND2NZ_FORBIAS(src_scope, dst_scope, src_dim, dst_dim, type)    \
  DECLARE_ND2NZ_FORBIAS(src_scope, dst_scope, src_dim, dst_dim, type) {        \
    copy_##src_scope##_to_##dst_scope##_multi_nd2nz_core<type, true>(          \
        src, dst, l2_cache_mode);                                              \
  }

// clang-format off
#define DECLARE_ND2NZ_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, type)   \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_nd2nz_##type##_prealloc(                                        \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst, int32_t l2_cache_mode)

#define REGISTE_ND2NZ_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, type)   \
  DECLARE_ND2NZ_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, type) {       \
    copy_##src_scope##_to_##dst_scope##_multi_nd2nz_core<type, false, true>(   \
        src, dst, l2_cache_mode);                                              \
  }

#define DECLARE_ND2NZ_FORBIAS_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, \
                                       type)                                   \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_nd2nz_forbias_##type##_prealloc(                                \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst, int32_t l2_cache_mode)

#define REGISTE_ND2NZ_FORBIAS_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, \
                                       type)                                   \
  DECLARE_ND2NZ_FORBIAS_PREALLOC(src_scope, dst_scope, src_dim, dst_dim,       \
                                 type) {                                       \
    copy_##src_scope##_to_##dst_scope##_multi_nd2nz_core<type, true, true>(    \
        src, dst, l2_cache_mode);                                              \
  }
// clang-format on

extern "C" {
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, half);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, float);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, bfloat16_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, int32_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, uint32_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, int16_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, uint16_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, int8_t);
DECLARE_ND2NZ_BATCH(gm, cbuf, 3, 5, uint8_t);

DECLARE_ND2NZ(gm, cbuf, 2, 4, half);
DECLARE_ND2NZ(gm, cbuf, 2, 4, float);
DECLARE_ND2NZ(gm, cbuf, 2, 4, bfloat16_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, int32_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, uint32_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, int16_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, uint16_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, int8_t);
DECLARE_ND2NZ(gm, cbuf, 2, 4, uint8_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, half);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, float);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, bfloat16_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, int32_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, uint32_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, int16_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, uint16_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, int8_t);
DECLARE_ND2NZ_FORBIAS(gm, cbuf, 2, 4, uint8_t);
}
#endif // HIVM_MLIR_TEMPLATE_ND2NZ_UTILS_H
